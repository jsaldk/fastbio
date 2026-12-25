# trnascan-fast

> **Original Tool:** [tRNAscan-SE](http://lowelab.ucsc.edu/tRNAscan-SE/) (Transfer RNA Gene Detection in Genomic Sequence)  
> **Original Authors:** Todd M. Lowe and Sean R. Eddy (with first-pass algorithms by G.A. Fichant & C. Burks and A. Pavesi et al.)  
> **Original Papers:**  
> - Lowe T.M. & Eddy S.R., *"tRNAscan-SE: A program for improved detection of transfer RNA genes in genomic sequence"*, *Nucleic Acids Research* 25(5):955–964 (1997), [doi:10.1093/nar/25.5.955](https://doi.org/10.1093/nar/25.5.955)  
> - Fichant G.A. & Burks C., *"Identifying potential tRNA genes in genomic DNA sequences"*, *J. Mol. Biol.* 220:659–671 (1991)  
> - Pavesi A. et al., *"Identification of new eukaryotic tRNA genes in genomic DNA databases by a multistep weight matrix analysis of transcriptional control regions"*, *Nucleic Acids Research* 22:1247–1256 (1994)  
> - Eddy S.R. & Durbin R., *"RNA sequence analysis using covariance models"*, *Nucleic Acids Research* 22:2079–2088 (1994)  
> **Upstream License:** GNU GPL v2  
>
> *This clean-room MIT-licensed native implementation is provided purely for convenience, lower overhead, and runtime speed — all scientific credit belongs to the original authors. Please cite Lowe & Eddy (1997)!*

## Overview

`trnascan-fast` v0.2.0 is a clean-room, zero-dependency pure-Rust (`std`-only) + C11 AVX-512/AVX2/scalar SIMD + optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 drop-in acceleration of **tRNAscan-SE**.

- **What's new in v0.2.0:**
  - **Stage 2 cloverleaf DP (~2.7x–3.4x faster, 100% byte-exact):** Deduplicated D-arm core evaluation across bridge shifts `0..=2` (eliminating 3× redundant scoring), added tight exact upper-bound pruning before D-arm and anticodon-arm loops, lazy variable-arm hairpin evaluation, and SeC `TCA` anticodon pre-filtering prior to D-arm scoring.
  - **Streaming plain-FASTA reader (~40%–48% lower Peak RSS):** Eliminates buffering the full raw FASTA file alongside the encoded sequence buffer for non-gzip inputs.
  - **Tighter Stage 1 SIMD:** Two-load `alignr` sliding window (`_mm256_alignr_epi8` / `_mm512_alignr_epi8`) and zero scalar B-box re-scoring using strictly unaligned loads/stores.
  - **Better multi-contig Stage 2 load balancing & buffered output:** Fine-grained contig sharding when `n_contigs < threads * 4`, pre-sized report buffers, and `BufWriter` file writes.

- **Pure CPU by default (`--device cpu`, `0 MiB` VRAM):** Never calls `dlopen` on any CUDA or NVIDIA shared library unless GPU execution is explicitly requested via `--device gpu`, `--gpu 1`, or `--device auto` (verified via `LD_DEBUG=libs`).
- **Zero external runtime dependencies:** The `trnascan-fast` binary links only `libc.so.6` and `libgcc_s.so.1` (includes built-in pure-Rust RFC 1952/1951 GZIP decompression for `.fa.gz` / `.fna.gz` inputs, zero Perl, zero Conda). Optional CUDA shared libraries (`libtrnascan_fast_cuda.so` for CUDA 13 and `libtrnascan_fast_cuda_cu12.so` for CUDA 12) link only `libc.so.6`.
- **Two-stage clean-room tRNA detection engine:**
  - **Stage 1 (Vectorized B-box + T-stem + A-box pre-filter):** Exact integer `int8`/`int32` B-box (`GTTCRANYC`) + 5-bp T-stem + A-box (`TRGYNNAR...GG`) dual-strand block scanner in C11 AVX-512 / AVX2 / scalar and CUDA warp-parallel kernels (`~3–8.5 Gbp/s`).
  - **Stage 2 (Anchored cloverleaf covariance DP):** Full canonical tRNA cloverleaf structural alignment covering Type I short variable loops, Type II long variable arms (`Ser`, `Leu`, `Tyr`), Selenocysteine (`SeC(p)`/`SeC(e)` 8-bp acceptor `TCA`), canonical 37/38 archaeal & eukaryotic introns (`-L` configurable), primary (`HMM`) vs secondary (`2'Str`) score decomposition (`-H`), and pseudogene flagging (`Pseudo`, disable with `-D`).
- **100% byte-exact determinism:** Identical tabular and `-f` secondary-structure SHA-256 across 1t, 16t, scalar, AVX2, AVX-512, `.fa.gz`, cgroup oversubscription (`taskset -c 0 -t 8`), `CUDA_VISIBLE_DEVICES="" --device auto`, CUDA 13, and CUDA 12 across multiple GPU architectures.
- **Drop-in tRNAscan-SE CLI & output compatibility:** Supports `-B`/`-P`, `-A`, `-E`, `-G`, `-O`, `-C`, `-H`, `-D`, `-L`, `-o`, `-f`, `-m`, `-a`, `-b`, `-q`, `-Q`, `-N`, `-y`, `-X`, `-g`, `-c`, `-M`, `-n`, `-s`, `-p`, `-l`, `--thread`/`-t`, plus `--device cpu|gpu|auto`, `--gpu 0|1`, and `--simd auto|avx512|avx2|scalar`.

## Benchmarks & Parity

Measured head-to-head against unmodified **tRNAscan-SE v1.23** on five real biological genomes across all three domains of life plus multi-genome metagenome cohorts:
1. *Aquifex aeolicus* VF5 (`1.55 Mbp`, bacterial `-B`, incl. Type II + `SeC(p)`).
2. *Escherichia coli* (`4.64 Mbp`, bacterial `-B`, incl. Type II + `SeC(p)` + `Pseudo`).
3. *Methanobrevibacter ruminantium* M1 (`2.94 Mbp`, archaeal `-A`, incl. archaeal introns + `Pseudo`).
4. Archaeon `CP002683.1` (`2.30 Mbp`, archaeal `-A`).
5. *Saccharomyces cerevisiae* S288c (`12.10 Mbp`, 16 chromosomes, general `-G`, 275 tRNAs incl. 59 eukaryotic introns).
6. Combined 5-genome real cohort (`23.52 Mbp`, 20 contigs, `-G`) and 4x tiled real metagenome cohort (`94.09 Mbp`, 80 contigs, `-G`).

### v0.1.0 → v0.2.0 CPU Upgrade (Default, `0 MiB` VRAM, AMD EPYC 7452)

Measured head-to-head on synthetic bacterial (`10 Mbp`, 1 contig, `-B`), eukaryotic (`30 Mbp`, 12 contigs, `-E`), and metagenome (`60 Mbp`, 24 contigs, `-G`) genomes with planted Type I, Type II, `SeC`, and intron-containing tRNAs on both strands:

```text
Workload                 Mode       Wall (v0.1.0 -> v0.2.0)   Wall Speedup   Stage 2 (v0.1.0 -> v0.2.0)   S2 Speedup   Peak RSS (v0.1.0 -> v0.2.0)   Parity
------------------------------------------------------------------------------------------------------------------------------------------------------------
Bacterial (10 Mbp, -B)   CPU 1t     1.38s -> 0.56s            2.46x          1.3250s -> 0.4648s           2.85x        20.0 MiB -> 12.0 MiB (-40%)   100% byte-exact
Bacterial (10 Mbp, -B)   CPU 8t     0.22s -> 0.11s            2.00x          0.1732s -> 0.0617s           2.81x        20.0 MiB -> 12.0 MiB (-40%)   100% byte-exact
Bacterial (10 Mbp, -B)   CPU 16t    0.13s -> 0.06s            2.17x          0.0915s -> 0.0333s           2.75x        20.0 MiB -> 12.0 MiB (-40%)   100% byte-exact
Eukaryotic (30 Mbp, -E)  CPU 1t     5.56s -> 1.97s            2.82x          5.3999s -> 1.8492s           2.92x        58.0 MiB -> 31.0 MiB (-47%)   100% byte-exact
Eukaryotic (30 Mbp, -E)  CPU 8t     1.02s -> 0.45s            2.27x          0.9014s -> 0.2645s           3.41x        58.0 MiB -> 31.0 MiB (-47%)   100% byte-exact
Eukaryotic (30 Mbp, -E)  CPU 16t    0.52s -> 0.25s            2.08x          0.3894s -> 0.1446s           2.69x        58.0 MiB -> 31.0 MiB (-47%)   100% byte-exact
Metagenome (60 Mbp, -G)  CPU 1t    11.01s -> 3.97s            2.77x         10.7008s -> 3.6358s           2.94x       116.0 MiB -> 60.0 MiB (-48%)   100% byte-exact
Metagenome (60 Mbp, -G)  CPU 8t     1.64s -> 0.74s            2.22x          1.3669s -> 0.5077s           2.69x       116.0 MiB -> 60.0 MiB (-48%)   100% byte-exact
Metagenome (60 Mbp, -G)  CPU 16t    1.17s -> 0.48s            2.44x          0.9026s -> 0.2827s           3.19x       116.0 MiB -> 60.0 MiB (-48%)   100% byte-exact
```

### CPU Mode (Default, `0 MiB` VRAM, AMD EPYC 7452, v0.1.0 Baseline vs Upstream)

```text
Workload                               Mode       Speedup   Time (Before -> After)   Peak RAM (Before -> After)   Parity vs tRNAscan-SE
------------------------------------------------------------------------------------------------------------------------------------------------------------
Aquifex aeolicus VF5 (1.55 Mbp, -B)    CPU 16t    518.5x    10.37s -> 0.02s           9.0 MiB ->   5.0 MiB        44/44 (100.0%) rec, 100.0% prec, 100% AC
Aquifex aeolicus VF5 (1.55 Mbp, -B)    CPU 1t      54.6x    10.37s -> 0.19s           9.0 MiB ->   5.0 MiB        100% byte-exact == CPU 16t (.fa == .fa.gz)
E. coli (4.64 Mbp, -B)                 CPU 16t    528.0x    26.40s -> 0.05s          10.0 MiB ->  11.0 MiB        88/88 (100.0%) rec,  98.9% prec, 98.9% AC
E. coli (4.64 Mbp, -B)                 CPU 1t      49.8x    26.40s -> 0.53s          10.0 MiB ->  10.0 MiB        100% byte-exact == CPU 16t
M. ruminantium M1 (2.94 Mbp, -A)       CPU 16t    332.5x    13.30s -> 0.04s           9.0 MiB ->   7.0 MiB        58/58 (100.0%) rec, 100% AC, 2/2 introns
M. ruminantium M1 (2.94 Mbp, -A)       CPU 1t      27.7x    13.30s -> 0.48s           9.0 MiB ->   7.0 MiB        100% byte-exact == CPU 16t
Archaeon CP002683.1 (2.30 Mbp, -A)     CPU 16t    361.0x    10.83s -> 0.03s          10.0 MiB ->   6.0 MiB        48/48 (100.0%) rec,  96.0% prec, 100% AC
S. cerevisiae S288c (12.10 Mbp, -G)    CPU 16t    121.3x    32.76s -> 0.27s          12.0 MiB ->  25.0 MiB       273/275 (99.3%) rec,  98.9% prec, 59/59 int
S. cerevisiae S288c (12.10 Mbp, -G)    CPU 1t      17.6x    32.76s -> 1.86s          12.0 MiB ->  25.0 MiB        100% byte-exact == CPU 16t
5-genome real cohort (23.52 Mbp, -G)   CPU 16t     78.1x    59.35s -> 0.76s          12.0 MiB ->  46.0 MiB        100% byte-exact (1t == 16t)
5-genome real cohort (23.52 Mbp, -G)   CPU 1t      17.0x    59.35s -> 3.50s          12.0 MiB ->  46.0 MiB        100% byte-exact (1t == 16t)
Metagenome cohort (94.09 Mbp, -G)      CPU 16t    ~151x     ~237s  -> 1.57s            n/r    -> 183.0 MiB        100% byte-exact (1t/16t/scalar/AVX2/auto)
Metagenome cohort (94.09 Mbp, -G)      CPU 1t     ~16.9x    ~237s  -> 14.01s           n/r    -> 183.0 MiB        100% byte-exact == CPU 16t
```

*Combined 5-genome parity (513 reference tRNAs across Bacteria, Archaea, and Eukaryotes):* **511/513 (99.61%) locus recall** (**100.00%** on all 511 standard/intron tRNAs; the only 2 uncalled loci are yeast `Undet/???`), **511/522 (97.89%) precision**, **511/511 (100.00%) strand agreement**, **510/511 (99.80%) exact anticodon agreement**, **61/61 (100.00%) archaeal & eukaryotic intron recall**, and **0 bp median coordinate difference**.

### GPU Mode (Opt-In `--device gpu`, Dual CUDA 13 / CUDA 12)

```text
Workload                             Mode                       GPU Stage 1   Total Wall Time   Peak Host RAM   Parity vs CPU
----------------------------------------------------------------------------------------------------------------------------------------
Aquifex aeolicus VF5 (1.55 Mbp, -B)  NVIDIA L40 (CC 8.9) CU13   0.0094s       0.89s             163.8 MiB       100% byte-exact sha256
Aquifex aeolicus VF5 (1.55 Mbp, -B)  NVIDIA L40 (CC 8.9) CU12   0.0054s       0.77s             161.3 MiB       100% byte-exact sha256
Aquifex aeolicus VF5 (1.55 Mbp, -B)  RTX A5000 (CC 8.6)  CU13   0.0009s       0.52s             166.3 MiB       100% byte-exact sha256
Aquifex aeolicus VF5 (1.55 Mbp, -B)  RTX A5000 (CC 8.6)  CU12   0.0009s       0.49s             165.9 MiB       100% byte-exact sha256
Metagenome (94.09 Mbp, 80 seqs, -G)  NVIDIA L40 (CC 8.9) CU13   0.0219s       9.85s–12.03s      253.9 MiB       100% byte-exact sha256
Metagenome (94.09 Mbp, 80 seqs, -G)  NVIDIA L40 (CC 8.9) CU12   0.2407s       10.07s            252.3 MiB       100% byte-exact sha256
Metagenome (94.09 Mbp, 80 seqs, -G)  RTX A5000 (CC 8.6)  CU13   0.0270s       12.80s–15.84s     256.1 MiB       100% byte-exact sha256
Metagenome (94.09 Mbp, 80 seqs, -G)  RTX A5000 (CC 8.6)  CU12   0.0278s       12.91s            256.1 MiB       100% byte-exact sha256
```

*Note:* GPU Stage 1 scans 94.09 Mbp (188.2 Mbp dual-strand) in **21.9–27.8 ms** (`~6.8–8.6 Gbp/s` including host/device transfers) with bounded VRAM (`< 64 MiB` working buffers). Total wall time in the GPU table above was measured on 2-core GPU compute shards where Stage 2 cloverleaf DP runs on host threads; on multi-core CPU servers, the default pure-CPU AVX2/AVX-512 engine (`1.57s` on 94.09 Mbp at 16t, `0 MiB` VRAM) is recommended for lowest latency.

## Drop-In Usage

Use `trnascan-fast` directly or via the drop-in `wrappers/tRNAscan-SE` symlink with standard tRNAscan-SE flags:

```bash
# Bacterial genome scan (pure CPU default, 0 MiB VRAM, plain or .fa.gz)
tRNAscan-SE -B -q -o trnas.out -f trnas.struct -m trnas.stats genome.fna

# Archaeal genome scan with primary/secondary score breakdown (-H) and 16 threads
tRNAscan-SE -A -H -q --thread 16 -o trnas.out -f trnas.struct archaea.fa.gz

# Eukaryotic / general multi-genome scan with opt-in GPU Stage 1 acceleration
tRNAscan-SE -G -q --device gpu --thread 16 -o trnas.out metagenome.fa
```

### Environment Overrides

- `TRNASCAN_FAST_SIMD=scalar|avx2|avx512` — override runtime CPUID SIMD dispatch (safely bounded by host CPU capabilities).
- `TRNASCAN_FAST_CUDA_LIB=/path/to/libtrnascan_fast_cuda.so` — explicit CUDA backend library path.
- `TRNASCAN_FAST_CUDA_DIR=/path/to/lib` — directory searched for `libtrnascan_fast_cuda.so` (CUDA 13) and `libtrnascan_fast_cuda_cu12.so` (CUDA 12).

## Building from Source

```bash
# Build pure-Rust + C11 SIMD binary (zero external crates)
cargo build --release
cargo test --release

# Build optional dual CUDA 13 + CUDA 12 shared libraries
./scripts/build_cuda.sh ./lib /usr/local/cuda-13 /usr/local/cuda-12

# Stage self-contained dist/ bundle with SHA256SUMS
./scripts/stage_dist.sh target/release/trnascan-fast ./lib ./dist
```

## License

MIT License (see `LICENSE`).
