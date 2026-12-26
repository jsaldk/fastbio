# seqtk-fast

A clean-room, zero-dependency, drop-in Rust + C11 SIMD (AVX-512BW+VL / AVX2 / scalar runtime dispatch) replacement for **seqtk 1.1** (`v0.2.0`) delivering **up to 63x+ speedup** on multi-core plain FASTQ/FASTA workloads (**1.4x–8.4x+** matched single-thread, **10x–63x+** at 16 threads, and **1.9x–4.1x+** on `.fastq.gz`) with **100% byte-identical MD5 parity** across all 17 subcommands, low streaming memory footprint, deterministic multi-threaded output (`-@ 1 == -@ 16`), and zero external runtime dependencies beyond `libc`/`libm`/`libgcc_s`.

## Attribution & License

`seqtk-fast` is an independent clean-room reimplementation of the CLI and sequence processing algorithms of **seqtk 1.1** (MIT License) by **Heng Li**:

> Heng Li. *seqtk: Toolkit for processing sequences in FASTA/Q formats.* https://github.com/lh3/seqtk

This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original author. Licensed under the MIT License (see [LICENSE](LICENSE)).

## Performance

Measured head-to-head against unmodified upstream **seqtk 1.1** (`1t` single-threaded) on a 1,000,000-read 150 bp Illumina-like FASTQ dataset (329.0 MB plain / 149.8 MB `.fq.gz`) and a 250 Mbp multi-contig genome FASTA (50 contigs x 5 Mbp = 253.1 MB, with N-tracts and GC-rich islands). All timings are medians of 5 interleaved repetitions on an x86_64 AVX2 host, with **100% byte-identical MD5 parity** verified on every workload and deterministic `-@ 1 == -@ 16`.

```text
Workload                     | Thr | seqtk 1.1 | seqtk-fast | Speedup | Orig RSS | Fast RSS | Parity
-----------------------------+-----+-----------+------------+---------+----------+----------+-------
comp (1M fq plain)           |  1t |    3.028s |     0.457s |    6.6x |    2.0MB |    5.0MB | EXACT
comp (1M fq plain)           | 16t |    3.028s |     0.048s |   63.0x |    2.0MB |   34.0MB | EXACT
comp (1M fq.gz)              |  1t |    4.769s |     1.391s |    3.4x |    2.0MB |    5.0MB | EXACT
comp (1M fq.gz)              | 16t |    4.769s |     1.165s |    4.1x |    2.0MB |   10.5MB | EXACT
fqchk (1M fq plain)          |  1t |    0.628s |     0.328s |    1.9x |    2.0MB |    2.0MB | EXACT
fqchk (1M fq plain)          | 16t |    0.628s |     0.036s |   17.7x |    2.0MB |   34.0MB | EXACT
fqchk (1M fq.gz)             |  1t |    2.251s |     1.248s |    1.8x |    2.0MB |    2.0MB | EXACT
fqchk (1M fq.gz)             | 16t |    2.251s |     1.181s |    1.9x |    2.0MB |    8.4MB | EXACT
seq -r (1M fq plain)         |  1t |    0.783s |     0.222s |    3.5x |    2.0MB |    5.0MB | EXACT
seq -r (1M fq plain)         | 16t |    0.783s |     0.051s |   15.3x |    2.0MB |  110.9MB | EXACT
seq -r (1M fq.gz)            |  1t |    2.453s |     1.160s |    2.1x |    1.0MB |    5.0MB | EXACT
seq -r (1M fq.gz)            | 16t |    2.453s |     1.197s |    2.0x |    1.0MB |   38.5MB | EXACT
seq -A -q 20 -n N (plain)    |  1t |    0.615s |     0.213s |    2.9x |    2.0MB |    5.0MB | EXACT
seq -A -q 20 -n N (plain)    | 16t |    0.615s |     0.047s |   13.2x |    2.0MB |   80.4MB | EXACT
seq -A -q 20 -n N (.gz)      |  1t |    2.255s |     1.143s |    2.0x |    1.0MB |    5.0MB | EXACT
seq -A -q 20 -n N (.gz)      | 16t |    2.255s |     1.179s |    1.9x |    1.0MB |   23.6MB | EXACT
trimfq (1M fq plain)         |  1t |    0.741s |     0.278s |    2.7x |    2.0MB |    5.0MB | EXACT
trimfq (1M fq plain)         | 16t |    0.741s |     0.072s |   10.3x |    2.0MB |  121.3MB | EXACT
trimfq (1M fq.gz)            |  1t |    2.382s |     1.213s |    2.0x |    2.0MB |    5.0MB | EXACT
trimfq (1M fq.gz)            | 16t |    2.382s |     1.198s |    2.0x |    2.0MB |   35.4MB | EXACT
subseq (100k names, 1M fq)   |  1t |    0.574s |     0.332s |    1.7x |   11.0MB |   14.0MB | EXACT
subseq (10k BED, 250M fa)    |  1t |    0.304s |     0.136s |    2.2x |    7.0MB |   11.0MB | EXACT
sample -s 42 0.1 (1M fq)     |  1t |    0.378s |     0.150s |    2.5x |    2.0MB |    5.0MB | EXACT
cutN (250M genome fa)        |  1t |    1.395s |     0.167s |    8.4x |    5.0MB |   12.0MB | EXACT
cutN (250M genome fa)        | 16t |    1.395s |     0.103s |   13.6x |    5.0MB |  223.3MB | EXACT
gc (250M genome fa)          |  1t |    2.848s |     2.108s |    1.4x |    5.0MB |   11.0MB | EXACT
gc (250M genome fa)          | 16t |    2.848s |     0.217s |   13.1x |    5.0MB |  173.5MB | EXACT
```

*(Note: standard single-member `.fq.gz` decompression is inherently sequential; `zlib-rs` inflates 329 MB in ~1.12 s vs ~2.3 s for system `libz`, so `.fq.gz` workloads reach ~2x–4.1x speedup while overlapping SIMD processing with decompression. Multi-threaded plain-file workloads run at 6–9 GB/s end-to-end.)*

## v0.2.0 Improvements vs v0.1.0

Interleaved 3-repetition median benchmark on an x86_64 AVX2 host (1M 150 bp Illumina-like FASTQ, 327.9 MB plain / 135.6 MB `.fq.gz`, and 250 Mbp multi-contig genome FASTA, 253.1 MB). Every workload verified with **100% byte-identical MD5 parity** against `v0.1.0` and deterministic `-@ 1 == -@ 16`.

```text
Workload                 | Thr |  v0.1.0 |  v0.2.0 | Speedup | v0.1 RSS | v0.2 RSS | Parity
-------------------------+-----+---------+---------+---------+----------+----------+-------
comp (1M fq plain)       |  1t |  0.467s |  0.351s |   1.33x |    5.0MB |    6.0MB | EXACT
comp (1M fq plain)       |  8t |  0.070s |  0.058s |   1.21x |   18.0MB |   20.9MB | EXACT
comp (1M fq plain)       | 16t |  0.047s |  0.041s |   1.15x |   45.9MB |   45.0MB | EXACT
comp (1M fq.gz)          |  1t |  1.250s |  1.146s |   1.09x |    5.0MB |    4.0MB | EXACT
subseq (100k names, fq)  |  1t |  0.260s |  0.224s |   1.16x |   14.0MB |   14.0MB | EXACT
seq -A -q 20 -n N (pl)   |  1t |  0.329s |  0.297s |   1.11x |    5.0MB |    5.0MB | EXACT
sample -s 42 0.1 (pl)    |  1t |  0.184s |  0.167s |   1.10x |    4.0MB |    5.0MB | EXACT
seq -r (1M fq plain)     |  1t |  0.401s |  0.371s |   1.08x |    4.0MB |    5.0MB | EXACT
fqchk (1M fq plain)      |  1t |  0.321s |  0.303s |   1.06x |    2.0MB |    3.0MB | EXACT
fqchk (1M fq plain)      | 16t |  0.037s |  0.036s |   1.04x |   34.0MB |   34.0MB | EXACT
trimfq (1M fq plain)     |  1t |  0.626s |  0.588s |   1.06x |    4.0MB |    5.0MB | EXACT
gc (250M genome fa)      |  1t |  2.075s |  1.979s |   1.05x |   11.0MB |   11.0MB | EXACT
seq -A (1M fq plain)     | 16t |  0.137s |  0.131s |   1.04x |   83.8MB |   81.7MB | EXACT
```

Key `v0.2.0` changes:
- **2-`memchr` 4-line FASTQ fast path** (`src/fastx.rs`): skips the `+` line and quality-line `memchr` scans on standard `+\n` records matching sequence length, plus a 1 MB `StreamReader` buffer and 2-digit decimal LUT (`DIGITS2`) in `push_u64`.
- **Register-accumulated `comp` + carried CpG state + SSE2 16-byte tails** (`csrc/seqtk_simd_{avx2,avx512}.c`): keeps ACGTN/CpG totals in registers, avoids per-block `nt16` table lookups across boundaries, and handles 150 bp tails in SSE2 for both `comp` and `revcomp_copy`/`reverse_copy`.
- **Unaligned-only AVX-512 loads/stores** (`csrc/seqtk_simd_avx512.c`): zero aligned ZMM load/store ops anywhere.
- **Tight nested `gc_scan` loop & branchless step table** (`csrc/seqtk_simd_base.c`): eliminates the outer `sc == 0.0` check while extending high-GC/AT runs.
- **Pre-reserved output buffers & doubled `fqchk` `u16` batch** (`src/cmd_{seq,comp,trimfq,fqchk}.rs`): halves `seq -A` chunk capacity hint, reduces capacity checks per record, and doubles `FLUSH_BATCH` to `65535`.
- **Zero `cargo clippy --all-targets -- -D warnings` issues** across the entire codebase.

## Architecture

- **Runtime-dispatched C11 SIMD (`csrc/seqtk_simd_{avx512,avx2,base,dispatch}.c`)**: Detects AVX-512BW+VL, AVX2, or scalar fallback at startup via `__builtin_cpu_supports`, compiling each ISA in an isolated translation unit (`-mavx512f -mavx512bw -mavx512vl` / `-mavx2` / baseline).
  - Vectorized `pshufb`/lane-swap reverse-complement and quality byte reversal (`seq -r`).
  - Vectorized bitmask ACGTN + CpG dinucleotide counting with exact scalar fallback for IUPAC ambiguity codes (`comp`).
  - L1-resident `u16` per-position base + Phred quality histograms flushed periodically to `i64` (`fqchk`).
  - SIMD quality masking (`seq -q`/`-X`/`-n`), uppercase (`seq -U`), ambiguity detection (`seq -N`), quality shifting (`seq -V`), all-high-quality Mott skip (`trimfq`), and N-tract / het / GC scanners (`cutN`, `listhet`, `gc`).
- **Low-RSS zero-copy streaming & parallel `pread` pipeline (`src/fastx.rs`, `src/parallel.rs`)**:
  - Single-threaded mode streams through a reusable 512 KB buffer (~2–14 MB peak RSS) with a fast-path 4-line FASTQ scanner (`memchr`-accelerated) and pure-Rust `flate2`/`zlib-rs` transparent gzip support (no `libz.so` runtime dependency).
  - Multi-threaded mode (`-@ N` or `SEQTK_THREADS`, auto-scaling up to 16 threads on large plain files >= 2 MB) probes exact record boundaries via `pread`, distributes work across threads with deadlock-free bounded queues (unconditionally closed on any error or `EPIPE`), and reassembles deterministic byte-identical output.
- **Zero-malloc arena region table (`RegMap`)**: Packs BED / name lists into a single contiguous byte arena with inline first-interval slots, eliminating hundreds of thousands of heap allocations in `subseq`, `comp -r`, and `seq -M`.

## Supported seqtk 1.1 Subcommands

All 17 documented `seqtk 1.1` subcommands (plus `hrun` and `kfreq`) with drop-in CLI flags and transparent plain / `.gz` / stdin (`-`) support:

- `seq` (`-q`, `-X`, `-n`, `-l`, `-Q`, `-s`, `-f`, `-M`, `-L`, `-c`, `-r`, `-A`/`-a`, `-C`, `-N`, `-1`, `-2`, `-V`, `-U`)
- `comp` (`-u`, `-r`)
- `fqchk` (`-q`)
- `trimfq` (`-q`, `-l`, `-b`, `-e`, `-L`)
- `subseq` (`-t`, `-l`)
- `sample` (`-s`, `-2` — exact 64-bit Mersenne Twister `MT19937-64` parity)
- `mergepe`, `dropse`, `rename`, `cutN`, `gc`, `hety`, `mutfa`, `mergefa`, `famask`, `randbase`, `listhet` (plus `hrun`, `kfreq`)
- Control workers with `-@ <N>` (before or after a supported subcommand) or `SEQTK_THREADS=<N>`. Use `0` for automatic selection and `1` for a single thread. Worker requests are capped at 23 for regular uncompressed files and 22 for streams, leaving room for the coordinator and stream reader. For smaller allocations, include those helper threads when choosing a count.

## Building & Drop-in Usage

```bash
cargo build --release
```

Drop-in wrapper (safe to symlink into any `PATH` directory):

```bash
wrappers/seqtk seq -r reads.fastq.gz > revcomp.fastq
wrappers/seqtk -@ 16 comp reads.fastq > comp.tsv
wrappers/seqtk fqchk reads.fastq.gz > qc.tsv
```
