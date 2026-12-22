# cutadapt-fast

A clean-room, drop-in Rust + C11 SIMD (AVX-512 / AVX2 / scalar runtime dispatch) replacement for **Cutadapt 3.1** delivering up to **19x matched-thread CPU speedup** (**46–90x** vs single-threaded upstream) with **100% byte-for-byte FASTQ/FASTA trimming parity**, lower memory usage, deterministic multi-threaded output (`-j 1` == `-j 16`), and zero external runtime dependencies beyond `libc`/`libm`/`libgcc_s`.

## Attribution & License

`cutadapt-fast` is an independent clean-room reimplementation of the CLI and trimming algorithms of **Cutadapt 3.1** (MIT License):

> Marcel Martin. *Cutadapt removes adapter sequences from high-throughput sequencing reads.* **EMBnet.journal**, 17(1):10–12, May 2011. https://doi.org/10.14806/ej.17.1.200

Licensed under the MIT License (see [LICENSE](LICENSE)).

## Performance

Measured head-to-head against unmodified upstream **Cutadapt 3.1** on realistic 150 bp Illumina datasets (500,000 single-end reads / 500,000 paired-end pairs = 1,000,000 reads; mixed TruSeq/Nextera adapters at varied offsets, partial 3' overhangs of 3–15 bp, 1–2 mismatches/indels, linked adapters, low-quality 3' tails, and N-bases). All timings are medians of 5 interleaved repetitions on a 128-core x86_64 AVX2 host, with **100% exact MD5 parity** verified on every workload and deterministic `-j 1 == -j 16`.

### Compute & Pipeline Throughput (500k SE / 1M PE reads, `-o /dev/null`)

```text
Workload                                 | Thr | Cutadapt 3.1 | cutadapt-fast | Speedup | Orig RSS | Fast RSS | Parity
-----------------------------------------+-----+--------------+---------------+---------+----------+----------+-------
SE plain 500k (-a -q 20 -m 30)           |  1t |       6.242s |        0.428s |   14.6x |  16.0 MB |   8.0 MB | EXACT
SE plain 500k (-a -q 20 -m 30)           | 16t |       0.944s |        0.135s |    7.0x |  36.0 MB |  30.0 MB | EXACT
PE plain 500k pairs (-a -A -q 20 -m 30)  |  1t |      13.043s |        0.849s |   15.4x |  17.0 MB |  15.0 MB | EXACT
PE plain 500k pairs (-a -A -q 20 -m 30)  | 16t |       1.781s |        0.164s |   10.9x |  61.2 MB |  49.4 MB | EXACT
SE linked + -n 2 500k                    |  1t |      12.991s |        0.679s |   19.1x |  16.0 MB |   8.0 MB | EXACT
SE linked + -n 2 500k                    | 16t |       1.485s |        0.144s |   10.3x |  44.3 MB |  28.6 MB | EXACT
```

At 16 threads, `cutadapt-fast` processes **6.1M paired-end reads/sec (366M reads/min)** — **79.5x** faster than single-threaded Cutadapt 3.1 on PE and **90.2x** faster on linked adapters + `-n 2`, while using less RAM than upstream at every thread count.

### End-to-End File-to-File & Compressed `.fastq.gz` I/O (500k SE / 1M PE reads)

```text
Workload                                 | Thr | Cutadapt 3.1 | cutadapt-fast | Speedup | Orig RSS | Fast RSS | Parity
-----------------------------------------+-----+--------------+---------------+---------+----------+----------+-------
SE plain 500k (-a -q 20 -m 30)           |  1t |       7.864s |        0.879s |    9.0x |  16.0 MB |   8.0 MB | EXACT
SE plain 500k (-a -q 20 -m 30)           | 16t |       2.269s |        0.678s |    3.3x |  36.6 MB |  82.1 MB | EXACT
SE .fastq.gz -> .fastq.gz 500k           |  1t |      21.695s |        6.718s |    3.2x |  18.0 MB |  12.0 MB | EXACT
SE .fastq.gz -> .fastq.gz 500k           | 16t |       2.390s |        1.130s |    2.1x |  50.3 MB |  72.2 MB | EXACT
SE .fastq.gz -> .fastq.gz -Z (lvl 1)     |  1t |      13.996s |        2.747s |    5.1x |  18.0 MB |  13.0 MB | EXACT
SE .fastq.gz -> .fastq.gz -Z (lvl 1)     | 16t |       2.399s |        1.485s |    1.6x |  34.6 MB |  79.3 MB | EXACT
PE plain 500k pairs (-a -A -q 20 -m 30)  |  1t |      16.398s |        2.190s |    7.5x |  17.0 MB |  16.4 MB | EXACT
PE plain 500k pairs (-a -A -q 20 -m 30)  | 16t |       3.046s |        1.725s |    1.8x |  65.7 MB | 170.5 MB | EXACT
PE .fastq.gz -> .fastq.gz 500k pairs     |  1t |      39.709s |       11.501s |    3.5x |  19.0 MB |  20.6 MB | EXACT
PE .fastq.gz -> .fastq.gz 500k pairs     | 16t |       4.662s |        0.978s |    4.8x |  52.8 MB |  95.9 MB | EXACT
SE linked + -n 2 500k                    |  1t |      13.340s |        1.052s |   12.7x |  16.0 MB |   8.0 MB | EXACT
SE linked + -n 2 500k                    | 16t |       1.633s |        0.341s |    4.8x |  49.0 MB |  75.7 MB | EXACT
```

*(Note: plain-text 16t file-to-file runs are largely bound by local disk writeback of 160–320 MB uncompressed FASTQ; `.fastq.gz` output uses parallel RFC 1952 multi-member gzip via pure-Rust `zlib-rs` at level 6 by default or level 1 with `-Z`, producing slightly smaller files than upstream while scaling across cores with concurrent R1/R2 decompression.)*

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
