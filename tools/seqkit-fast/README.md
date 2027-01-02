# seqkit-fast

`seqkit-fast` v0.3.0 is a clean-room Rust + C11 SIMD (AVX-512BW / AVX2 / scalar runtime dispatch) + `zlib-rs` drop-in accelerated replacement for SeqKit `v2.8.0` covering the 16 highest-impact FASTA/FASTQ subcommands.

## Highlights

- **Drop-in CLI parity:** identical subcommand names, global flags (`-j`, `-o`, `-w`, `-t`, `--id-regexp`, `--id-ncbi`, `-X`, `--compress-level`, `--quiet`, `-h`, `version`), stdin (`-`), and automatic `.gz` input/output handling.
- **Multi-ISA C11 SIMD with runtime dispatch:** separate AVX-512BW, AVX2, and scalar translation units selected at runtime via `__builtin_cpu_supports` (overrideable with `SEQKIT_SIMD=scalar|avx2|avx512`). Zero `-march=native` assumptions.
- **Pure-Rust `zlib-rs` gzip + parallel multi-member `.gz` writer:** zero dynamic `libz` dependency; depends only on `libc`, `libm`, `libgcc_s`, and `ld-linux`.
- **Strict FASTQ safety & determinism:** unconditional SIMD `memchr('\n')` record framing (handles variable-length reads and `Q=10` `'+'` / `'@'` quality lines safely), guaranteed channel closure on malformed FASTQ or corrupt `.fq.gz` errors without deadlock, and byte-identical output between `-j 1` and `-j 16` and between `scalar` and `avx2`.

## Supported Subcommands (16)

| Subcommand | Description |
| :--- | :--- |
| `stats` (`stat`) | Summary statistics (`-a`, `-T`, `-b`, `-N`, `-G`, `-E`, `-e`, `-S`, `-i`) |
| `seq` | Transform and filter (`-r`, `-p`, `-v`, `-u`, `-l`, `-g`, `-G`, `-m`, `-M`, `-Q`, `-R`, `-n`, `-i`, `-s`, `-q`, `--dna2rna`, `--rna2dna`) |
| `grep` | Search by ID, header, or sequence (`-p`, `-f`, `-r`, `-s`, `-n`, `-i`, `-v`, `-C`, `-m`, `-d`, `-P`, `-R`, `-c`) |
| `fx2tab` | Convert FASTA/Q to TSV with metrics (`-l`, `-g`, `-G`, `-B`, `-C`, `-q`, `-n`, `-i`, `-H`, `-s`, `-a`, `-Q`, `-I`) |
| `tab2fx` | Convert TSV back to FASTA/Q (`-p`, `-w`) |
| `rmdup` | Fast 128-bit XXH3 deduplication (`-s`, `-n`, `-i`, `-P`, `-D`, `-d`) |
| `sort` | Sort by ID, header, sequence, length, or non-gap bases (`-l`, `-b`, `-n`, `-s`, `-r`, `-i`, `-N`, `-2`) |
| `subseq` | Extract subsequences by coordinate region, BED, or GTF (`-r`, `-R`, `--bed`, `--gtf`, `-u`, `-d`, `-f`, `--chr`) |
| `translate` | 6-frame IUPAC DNA/RNA translation across 24 NCBI genetic codes (`-T`, `-f`, `-F`, `-M`, `-x`, `--clean`, `--trim`, `-s`, `-m`) |
| `fq2fa` | Streaming parallel FASTQ to FASTA conversion |
| `head` | Print first N records (`-n`) |
| `sample` | Deterministic sampling by proportion or count (`-p`, `-n`, `-s`, `-2`) |
| `sliding` | Sliding-window subsequence extraction (`-W`, `-s`, `-C`, `-g`, `-S`) |
| `locate` | Subsequence/motif coordinate finder (`-p`, `-f`, `-i`, `-d`, `-P`, `-r`, `--bed`, `-G`, `-m`, `-c`, `-M`) |
| `replace` | Regex replacement on headers or sequences (`-p`, `-r`, `-s`, `-i`, `{nr}`, `--nr-width`, `-k`) |
| `common` | Multi-file intersection by ID, header, or sequence (`-s`, `-n`, `-i`, `-P`) |

## Benchmarks (CPU)

Measured on Linux x86_64 (AMD EPYC 7452, AVX2), warm local storage, median of 3 interleaved runs comparing stock SeqKit `v2.8.0` vs `seqkit-fast` `v0.1.0`. Peak RSS recorded via `/usr/bin/time -v`. Every workload verified byte-identical (`cmp -s`, or `gzip -dc` for `.fq.gz`) on the full benchmark output.

Datasets:
- **1M FASTQ (`reads_1m.fq`, 310 MB; `reads_1m.fq.gz`, 139 MB):** 1,000,000 x 150 bp reads
- **50K IDs (`ids_50k.txt`):** 50,000 exact read IDs
- **200K DNA FASTA (`dna_200k.fa`, 119 MB):** 200,000 x 600 bp DNA sequences

### Multi-threaded (`-j 16`)

| Workload | SeqKit v2.8.0 -> `seqkit-fast` | Speedup | Peak RSS (Before -> After) | Parity |
| :--- | :--- | ---: | :--- | :---: |
| `translate -f 6` (200K DNA FASTA) | `15.77s -> 0.42s` | **37.8x** | `48.0 MB -> 82.1 MB` | exact |
| `grep -s -p` motif (1M FASTQ) | `3.71s -> 0.24s` | **15.6x** | `114.0 MB -> 6.0 MB` | exact |
| `rmdup -s` (1M FASTQ) | `5.26s -> 0.76s` | **6.9x** | `155.1 MB -> 83.4 MB` | exact |
| `stats -a -T` (1M FASTQ) | `1.56s -> 0.26s` | **5.9x** | `17.9 MB -> 7.0 MB` | exact |
| `fx2tab -l -g -q` (1M FASTQ) | `2.69s -> 0.50s` | **5.4x** | `48.0 MB -> 58.8 MB` | exact |
| `seq -r -p` (1M FASTQ) | `1.96s -> 0.41s` | **4.8x** | `19.0 MB -> 63.0 MB` | exact |
| `grep -f` 50K IDs (1M FASTQ) | `0.46s -> 0.19s` | **2.5x** | `47.0 MB -> 11.0 MB` | exact |
| `stats -a -T` (1M `.fq.gz`) | `3.63s -> 1.58s` | **2.3x** | `12.0 MB -> 5.0 MB` | exact |
| `fq2fa` (1M FASTQ) | `0.49s -> 0.23s` | **2.1x** | `10.0 MB -> 17.7 MB` | exact |
| `seq -r -p` E2E (1M `.fq.gz -> .fq.gz`) | `4.18s -> 2.23s` | **1.9x** | `30.0 MB -> 63.1 MB` | exact |

### Single-threaded (`-j 1`)

| Workload | SeqKit v2.8.0 -> `seqkit-fast` | Speedup | Peak RSS (Before -> After) | Parity |
| :--- | :--- | ---: | :--- | :---: |
| `translate -f 6` (200K DNA FASTA) | `15.30s -> 1.67s` | **9.2x** | `50.0 MB -> 6.0 MB` | exact |
| `grep -s -p` motif (1M FASTQ) | `2.79s -> 0.34s` | **8.2x** | `99.0 MB -> 5.0 MB` | exact |
| `rmdup -s` (1M FASTQ) | `4.73s -> 1.27s` | **3.7x** | `180.7 MB -> 56.4 MB` | exact |
| `fx2tab -l -g -q` (1M FASTQ) | `3.03s -> 0.86s` | **3.6x** | `49.0 MB -> 5.0 MB` | exact |
| `stats -a -T` (1M FASTQ) | `1.60s -> 0.49s` | **3.3x** | `9.0 MB -> 5.0 MB` | exact |
| `stats -a -T` (1M `.fq.gz`) | `5.07s -> 1.90s` | **2.7x** | `14.0 MB -> 5.0 MB` | exact |
| `seq -r -p` (1M FASTQ) | `1.97s -> 0.80s` | **2.5x** | `18.0 MB -> 5.0 MB` | exact |
| `fq2fa` (1M FASTQ) | `0.58s -> 0.38s` | **1.5x** | `19.0 MB -> 5.0 MB` | exact |
| `grep -f` 50K IDs (1M FASTQ) | `0.53s -> 0.42s` | **1.3x** | `52.0 MB -> 11.0 MB` | exact |
| `seq -r -p` E2E (1M `.fq.gz -> .fq.gz`) | `13.75s -> 11.45s` | **1.2x** | `23.0 MB -> 8.0 MB` | exact |

## v0.1.0 -> v0.2.0 Improvements (CPU)

Measured on Linux x86_64 (AMD EPYC 7452, AVX2), warm local storage, median of 3 runs comparing `seqkit-fast` `v0.1.0` vs `v0.2.0` on identical 1M x 150 bp FASTQ (`313 MB` plain, `133 MB` `.fq.gz`), 50K IDs, 200K x 600 bp DNA FASTA (`119 MB`), and 50K-interval BED inputs. Every workload verified byte-exact (`cmp -s`, or `gzip -dc` for `.fq.gz`) vs `v0.1.0` and `-j 1 == -j 16`.

Key changes in `v0.2.0`:
- **Fast safe chunk boundary scanning (`fastx.rs`):** O(1) jump to `1 MB` target boundary with `memmem` `\n@` / `\n>` search and 2-record validation for FASTQ (sequential fallback on ambiguity); workers still validate every record strictly.
- **Buffer recycling (`pipeline.rs`, `stats.rs`, `rmdup.rs`):** bounded free-list channels reuse `1 MB` raw chunk and output buffers across reader, workers, and writer.
- **Zero-reparse `rmdup` + identity hashing + SIMD RNA check (`rmdup.rs`):** pre-hashed 128-bit XXH3 `HashSet`, `memchr2` `'U'`/`'u'` scan, and direct span copying for FASTQ.
- **Thread-local 4-way quality histogram (`stats.rs`):** eliminates per-read histogram zeroing and store-to-load stalls on repeated quality bytes.
- **Precomputed `memmem::Finder` (`grep.rs`) and allocation-free `itoa` formatting (`subseq.rs`).**
- **2x unrolled AVX-512BW GC/gap counting (`seq_simd_avx512.c`):** unaligned `_mm512_loadu_si512` only.

| Workload | Threads | `v0.1.0 -> v0.2.0` | Speedup | Peak RSS (`v0.1.0 -> v0.2.0`) | Parity |
| :--- | ---: | :--- | ---: | :--- | :---: |
| `rmdup -s --quiet` (1M FASTQ) | `-j 1` | `0.440s -> 0.250s` | **1.76x** | `8.0 MB -> 10.0 MB` | exact |
| `rmdup -s --quiet` (1M FASTQ) | `-j 16` | `0.200s -> 0.120s` | **1.67x** | `33.5 MB -> 16.0 MB` | exact |
| `grep -s -p` motif (1M FASTQ) | `-j 8` | `0.200s -> 0.120s` | **1.67x** | `6.0 MB -> 9.0 MB` | exact |
| `grep -s -p` motif (1M FASTQ) | `-j 16` | `0.170s -> 0.110s` | **1.55x** | `6.0 MB -> 9.0 MB` | exact |
| `grep -s -p` motif (1M FASTQ) | `-j 1` | `0.310s -> 0.210s` | **1.48x** | `5.0 MB -> 6.0 MB` | exact |
| `seq -r -p` (1M FASTQ) | `-j 16` | `0.160s -> 0.110s` | **1.45x** | `19.8 MB -> 30.0 MB` | exact |
| `fq2fa` (1M FASTQ) | `-j 16` | `0.160s -> 0.110s` | **1.45x** | `11.6 MB -> 14.0 MB` | exact |
| `fq2fa` (1M FASTQ) | `-j 8` | `0.170s -> 0.120s` | **1.42x** | `5.0 MB -> 10.0 MB` | exact |
| `subseq -r 10:120` (1M FASTQ) | `-j 8` | `0.170s -> 0.120s` | **1.42x** | `11.7 MB -> 12.0 MB` | exact |
| `grep -f` 50K IDs (1M FASTQ) | `-j 1` | `0.220s -> 0.160s` | **1.38x** | `11.0 MB -> 12.0 MB` | exact |
| `rmdup -s --quiet` (1M FASTQ) | `-j 8` | `0.180s -> 0.130s` | **1.38x** | `12.0 MB -> 15.0 MB` | exact |
| `fq2fa` (1M FASTQ) | `-j 1` | `0.160s -> 0.120s` | **1.33x** | `5.0 MB -> 6.0 MB` | exact |
| `stats -a -T` (1M FASTQ) | `-j 8` | `0.160s -> 0.120s` | **1.33x** | `7.0 MB -> 8.0 MB` | exact |
| `seq -r -p` (1M FASTQ) | `-j 8` | `0.170s -> 0.130s` | **1.31x** | `10.8 MB -> 19.0 MB` | exact |
| `stats -a -T` (1M FASTQ) | `-j 16` | `0.170s -> 0.130s` | **1.31x** | `7.0 MB -> 9.0 MB` | exact |
| `grep -f` 50K IDs (1M FASTQ) | `-j 16` | `0.180s -> 0.140s` | **1.29x** | `11.0 MB -> 13.0 MB` | exact |
| `subseq --bed` 50K (200K FASTA) | `-j 1` | `0.100s -> 0.080s` | **1.25x** | `20.0 MB -> 20.0 MB` | exact |
| `seq -r -p` (1M FASTQ) | `-j 1` | `0.290s -> 0.250s` | **1.16x** | `5.0 MB -> 7.0 MB` | exact |
| `stats -a -T` (1M FASTQ) | `-j 1` | `0.360s -> 0.320s` | **1.12x** | `5.0 MB -> 6.0 MB` | exact |
| `seq -r -p` E2E (1M `.fq.gz -> .fq.gz`) | `-j 8` | `1.090s -> 1.060s` | **1.03x** | `28.4 MB -> 44.5 MB` | exact |
| `stats -a -T` (1M `.fq.gz`) | `-j 16` | `1.050s -> 1.020s` | **1.03x** | `5.0 MB -> 7.0 MB` | exact |
| `seq -r -p` E2E (1M `.fq.gz -> .fq.gz`) | `-j 1` | `7.740s -> 7.680s` | **1.01x** | `8.0 MB -> 10.0 MB` | exact |
| `seq -r -p` E2E (1M `.fq.gz -> .fq.gz`) | `-j 16` | `1.070s -> 1.070s` | **1.00x** | `55.5 MB -> 69.4 MB` | exact |

## v0.2.0 -> v0.3.0 Improvements (CPU)

Measured on Linux x86_64 (AMD EPYC 7452, AVX2), warm local storage, median of 3 runs comparing stock SeqKit `v2.8.0`, `seqkit-fast` `v0.2.0`, and `seqkit-fast` `v0.3.0` on 1M x 150 bp FASTQ (`326 MB` plain, `137 MB` `.fq.gz`), 50K IDs, and 200K x 600 bp DNA FASTA (`124 MB`). Every workload verified byte-exact (`cmp -s`) vs `v0.2.0` and `-j 1 == -j 8 == -j 16`.

Key changes in `v0.3.0`:
- **Zero-copy `mmap` chunking (`fastx.rs`, `pipeline.rs`, `stats.rs`, `rmdup.rs`, `grep.rs`, `sample.rs`):** eliminates reader-thread `read()` + `copy_within` + `extend_from_slice` copies for plain regular non-gzip files, with safe fallback to streaming `FastxChunkReader` for stdin, `.gz`, small files, or ambiguous boundaries.
- **Lock-free parallel `stats` dispatch (`stats.rs`):** workers pull `mmap` chunk ranges via `AtomicUsize` with zero channel overhead.
- **Unified `fx2tab` pipeline (`fx2tab.rs`):** reuses `run_parallel_files_with_header` for `mmap` input and output buffer recycling.
- **Zero-alloc `mmap` `sort` (`sort.rs`):** stores compact byte-span offsets instead of per-record `Vec<u8>` allocations for single plain FASTA/FASTQ files.
- **Fast-path `translate` inner loop (`translate.rs`):** hoists optional flag checks out of the per-codon loop and writes directly into a pre-sized slice.
- **Larger `1 MB` I/O buffers (`io.rs`) and `HashScratch` recycling (`rmdup.rs`, `grep.rs`).**
- **Derived version string (`main.rs`):** `VERSION_STR` uses `CARGO_PKG_VERSION`.

| Workload | Threads | `v0.2.0 -> v0.3.0` | Speedup vs `v0.2.0` | Speedup vs Stock |
| :--- | ---: | :--- | ---: | ---: |
| `sort -l` (200K DNA FASTA) | `-j 1` | `0.180s -> 0.062s` | **2.90x** | **15.0x** |
| `stats -a -T` (1M FASTQ) | `-j 16` | `0.136s -> 0.051s` | **2.67x** | **13.7x** |
| `grep -s -p` motif (1M FASTQ) | `-j 16` | `0.145s -> 0.055s` | **2.64x** | **43.0x** |
| `grep -f` 50K IDs (1M FASTQ) | `-j 16` | `0.162s -> 0.062s` | **2.61x** | **7.5x** |
| `seq -r -p` (1M FASTQ) | `-j 8` | `0.144s -> 0.060s` | **2.40x** | **16.8x** |
| `rmdup -s --quiet` (1M FASTQ) | `-j 8` | `0.140s -> 0.068s` | **2.06x** | **38.5x** |
| `fq2fa` (1M FASTQ) | `-j 16` | `0.119s -> 0.058s` | **2.05x** | **4.5x** |
| `seq -r -p` (1M FASTQ) | `-j 16` | `0.111s -> 0.056s` | **1.98x** | **18.4x** |
| `rmdup -s --quiet` (1M FASTQ) | `-j 16` | `0.117s -> 0.059s` | **1.98x** | **45.7x** |
| `translate -f 6` (200K DNA FASTA) | `-j 16` | `0.132s -> 0.070s` | **1.89x** | **157.5x** |
| `fx2tab -l -g -q` (1M FASTQ) | `-j 16` | `0.116s -> 0.062s` | **1.87x** | **28.3x** |
| `translate -f 6` (200K DNA FASTA) | `-j 1` | `1.014s -> 0.563s` | **1.80x** | **19.3x** |
| `translate -f 6` (200K DNA FASTA) | `-j 8` | `0.159s -> 0.098s` | **1.62x** | **113.1x** |
| `stats -a -T` (1M `.fq.gz`) | `-j 16` | `1.088s -> 1.068s` | **1.02x** | **2.3x** |
| `seq -r -p` (1M `.fq.gz`) | `-j 8` | `1.039s -> 1.046s` | **0.99x** | **2.3x** |

## Building from Source

```bash
cargo build --release
cargo test
```

## Verification Summary

- **Parity suite:** 57/57 scenarios pass (`cmp -s` byte-exact vs SeqKit `v2.8.0` across all 16 subcommands, plus deterministic `sample`, `-j 1 == -j 16`, `scalar == avx2`, and single-core `taskset -c 0 ... -j 8` oversubscription smoke).
- **Regression tests:** `cargo test` passes 4/4 integration suites covering `L -> L-2` variable-length FASTQ reads, `Q=10` `'+'` / `'@'` quality lines, malformed FASTQ and corrupt `.fq.gz` fail-fast `<2s` at `-j 1,2,4` without deadlock, and thread/SIMD determinism.

## License

MIT — see [LICENSE](LICENSE).

## Experimental natural ordering

Build with `cargo build --release --features blood-backport` to try cached numeric keys for `sort -N`. Eligible 64-bit mapped inputs with at least 2,048 records use the existing numeric field for each key. Exact comparisons resolve every tie. A monotonic sample skips key construction. The alternative comparator also handles streaming and two-pass natural sorts. The default build keeps the original logic. Blood is only used for prototyping.
