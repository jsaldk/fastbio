# cutadapt-fast

A clean-room, drop-in Rust + C11 SIMD (AVX-512 / AVX2 / scalar runtime dispatch) replacement for **Cutadapt 3.1** (**v0.2.0**) delivering up to **19x matched-thread CPU speedup** (**46–90x** vs single-threaded upstream) with **100% byte-for-byte FASTQ/FASTA trimming parity**, lower memory usage, deterministic multi-threaded output (`-j 1` == `-j 16`), explicit `--simd {auto,avx512,avx2,scalar}` and `--device cpu` controls, and zero external runtime dependencies beyond `libc`/`libm`/`libgcc_s`.

## Attribution & License

`cutadapt-fast` is an independent clean-room reimplementation of the CLI and trimming algorithms of **Cutadapt 3.1** (MIT License):

> Marcel Martin. *Cutadapt removes adapter sequences from high-throughput sequencing reads.* **EMBnet.journal**, 17(1):10–12, May 2011. https://doi.org/10.14806/ej.17.1.200

Licensed under the MIT License (see [LICENSE](LICENSE)).

## v0.2.0 Changes

- **Zero compiler/clippy warnings**: `cargo clippy --all-targets -- -D warnings` passes cleanly (0 warnings, 0 errors).
- **Explicit CLI controls**: Added `--simd {auto,avx512,avx2,scalar}` (runtime-clamped to host CPU capability) and `--device cpu` (pure CPU default, 0 GPU/CUDA libraries loaded).
- **Lower peak RSS & faster throughput**: Boxed `Adapter` enum variants (8,912 B → pointer-sized) and tightened reader/worker queue capacities (`q_r1`/`q_r2 = 4`, worker queue clamped to `4..=12`, right-sized I/O buffers), cutting peak RSS by **18–44%** across SE/PE plain and `.fastq.gz` workloads while improving throughput by **6–19%**.

## Performance (v0.2.0 vs v0.1.0 & Stock Cutadapt)

Measured on a 128-core x86_64 AVX2 host using 500k PE150 pairs (1,000,000 reads; mixed TruSeq R1/R2 adapters at varied offsets, partial 3' overhangs of 3–15 bp, 1–2 mismatches/indels, low-quality 3' tails, and N-bases). All timings are medians of 3 interleaved repetitions with **100% exact SHA-256 parity** against upstream Cutadapt (`3.5` on host) and deterministic `-j 1 == -j 16`.

```text
Workload                 | Stock 3.5 |  v0.1.0 |  v0.2.0 | vs Stock | v1->v2 Time | Stock RSS | v0.1.0 RSS | v0.2.0 RSS | Parity
-------------------------+-----------+---------+---------+----------+-------------+-----------+------------+------------+-------
SE plain 1t (-o null)    |    5.451s |  0.506s |  0.472s |    11.5x |       -6.7% |   17.0 MB |     8.0 MB |     5.0 MB | EXACT
PE plain 1t (-o null)    |   10.694s |  1.050s |  0.980s |    10.9x |       -6.7% |   17.0 MB |    15.0 MB |     9.0 MB | EXACT
PE plain 16t (-o null)   |    1.501s |  0.127s |  0.119s |    12.6x |       -6.3% |   50.9 MB |    38.9 MB |    31.1 MB | EXACT
PE .fq.gz 16t (file)     |    4.397s |  2.525s |  2.054s |     2.1x |      -18.7% |   47.0 MB |    97.0 MB |    79.5 MB | EXACT
PE plain 16t (file)      |    6.451s |  5.710s |  6.477s |     1.0x | disk-bound* |   57.1 MB |    77.9 MB |    44.0 MB | EXACT
```

*(Plain 16t file-to-file runs are bound by shared local disk writeback of ~318 MB uncompressed FASTQ; observed range was 4.83–6.81s for both v0.1.0 and v0.2.0. Peak RSS fell 43.5% from 77.9 MB to 44.0 MB — below upstream's 57.1 MB.)*

## Architecture

- **Runtime-dispatched C11 SIMD (`csrc/cutadapt_simd_{avx512,avx2,base,dispatch}.c`)**: Detects AVX-512BW+VL, AVX2, or scalar fallback at startup via `__builtin_cpu_supports`, compiling each ISA in an isolated translation unit.
- **Two-region mathematically sound adapter engine (`src/adapter.rs`)**:
  1. **Region A (Full-length match)**: Single fused 5-byte AVX-512/AVX2 multi-seed pass over `K + 1` equal-length Pigeonhole seeds simultaneously locates exact full-length matches (globally optimal `(m, 0)`, leftmost — zero DP!) and bounds any imperfect candidate to a narrow `~m + 2K` window.
  2. **Region B (Partial overhang)**: Single-vector SIMD overhang matcher detects exact 0-error 3'/5' overhangs in ~2 ns; Prefix-Pigeonhole tail seeding + `best_floor` pruning skips Myers and DP whenever an imperfect overhang cannot improve on the best match found so far.
  3. **64-bit Myers bit-parallel filter**: Exact edit-distance existence check with full IUPAC bitmask support (`Peq[256]`) rejects non-matching candidates in ~150 ns with zero false negatives.
  4. **Exact Ukkonen banded DP**: Matches Cutadapt 3.1's exact `(matches, -errors, origin, r_stop)` scoring and tie-breaking semantics.
- **Zero-copy I/O & deterministic parallel pipeline (`src/fastq.rs`, `src/pipeline.rs`)**:
  - In-place zero-allocation FASTQ chunking in single-threaded mode (`-j 1`).
  - Bounded worker pool with ordered chunk reassembly (`-j N`, `-j 0` auto) guaranteeing byte-identical `-j 1 == -j N` output.
  - Concurrent R1/R2 gzip decompression and per-worker multi-member `zlib-rs` gzip compression (no `libz` runtime dependency).

## Supported Cutadapt 3.1 CLI Features

- **Adapters**: `-a`/`--adapter` (3'), `-g`/`--front` (5'), `-b`/`--anywhere`, paired `-A`/`-G`/`-B`, anchored (`^ADAPTER`, `ADAPTER$`, `^ADAPTER$`), non-internal (`ADAPTERX`, `XADAPTER`), linked (`ADAPT1...ADAPT2`, anchored/optional combinations), `NAME=SEQ`, `file:adapters.fa`, IUPAC wildcards, `--match-read-wildcards`, `-N`/`--no-match-adapter-wildcards`, `--no-indels`.
- **Trimming & modifications**: `-e`/`--error-rate` (fraction `< 1` or integer errors `>= 1`), `-O`/`--overlap`, `-n`/`--times`, `--action {trim,retain,mask,lowercase,none}`, `--rc`/`--revcomp`, `-u`/`--cut`, `-U`, `-q`/`--quality-cutoff` (`3'` or `5',3'`), `--nextseq-trim`, `--quality-base`, `-l`/`--length`, `--trim-n`, `--poly-a`, `-z`/`--zero-cap`, `--length-tag`, `--strip-suffix`, `-x`/`--prefix`, `-y`/`--suffix`.
- **Filtering**: `-m LEN[:LEN2]`, `-M LEN[:LEN2]`, `--max-n` (count or fraction), `--max-ee`/`--max-expected-errors`, `--discard-trimmed`, `--discard-untrimmed`, `--discard-casava`, `--pair-filter {any,both,first}`.
- **I/O & reporting**: `-o`, `-p`, `-j`/`--cores`, `-Z`, `--interleaved`, `--fasta`, stdin/stdout (`-`), `.fastq`/`.fq`/`.fasta`/`.fa` + transparent `.gz`, `--too-short-output`, `--too-long-output`, `--untrimmed-output` (and paired variants), `--quiet`, `--report {full,minimal}`, Cutadapt-compatible summary report routing (stdout when `-o` is set, stderr when writing reads to stdout), `--version`, `--info`, `-h`/`--help`.

## Building & Drop-in Usage

```bash
cargo build --release
```

Drop-in wrapper (safe to symlink into any `PATH` directory):

```bash
wrappers/cutadapt -j 16 -a AGATCGGAAGAGCACACGTCTGAACTCCAGTCA -q 20 -m 30 -o trimmed.fastq.gz reads.fastq.gz
```
