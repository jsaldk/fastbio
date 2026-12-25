# kaiju-fast

> **Original Tool:** [Kaiju](https://github.com/bioinformatics-centre/kaiju)
> **Original Authors:** Peter Menzel, Kim Lee Ng, and Anders Krogh
> **Paper:** Menzel, P., Ng, K. L., & Krogh, A. (2016). *Fast and sensitive taxonomic classification for metagenomics with Kaiju*. *Nature Communications*, 7, 11257. [https://doi.org/10.1038/ncomms11257](https://doi.org/10.1038/ncomms11257)
> **License:** GPL-3.0-or-later
>
> *This clean-room native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their paper.*

Clean-room **Rust + C11 runtime-dispatched SIMD (AVX-512 / AVX2 / scalar)** drop-in acceleration of the Kaiju metagenomic taxonomic classifier and its companion utilities (`kaiju`, `kaijup`, `kaijux`, `mkbwt`, `mkfmi`, `kaijuReport`, `addTaxonNames`, `mergeOutputs`), with **100% byte-identical output parity**, **bidirectional `.fmi` index compatibility**, native `.gz` input support, and deterministic thread-count-independent output (`-z 1 == -z 16`).

---

## Key Engineering Highlights

- **Runtime-dispatched SIMD FM-index kernels:** 192-byte cache-line-aligned 128-symbol BWT blocks with automatic runtime CPUID dispatch (`AVX-512` → `AVX2` → `scalar`) and zero `-march=native` portability hazards.
- **5-mer direct suffix-interval LUT + 6-mer existence bitset:** built in one parallel pass at load time, enabling Boyer-Moore stride skipping over non-matching query frames and eliminating ~70% of Phase-1 LF-mapping steps.
- **8-way software-pipelined batch suffix resolution:** resolves uncached suffix-array checkpoints across 512-read chunks in parallel memory lanes (8× MLP), paired with per-thread L2-resident suffix and single-interval LCA caches.
- **O(1) incremental SEG low-complexity pre-filter:** zero-allocation fixed-point sliding-window entropy gate matching NCBI BLAST+ SEG (`-x`) byte-for-byte.
- **Low-RSS streaming taxonomy & filtered `names.dmp` loading:** eliminates millions of per-node string allocations, cutting `kaijuReport` / `addTaxonNames` memory by ~24× (`412 MiB → 17 MiB`) while running ~7.8× faster.
- **Unconditional SIMD `memchr(b'\n')` FASTA/FASTQ/`.gz` parser:** safe on variable-length reads (`L → L-2`), quality strings beginning with `'+'` (`Q=10`), and pure-Rust `zlib-rs` decompression with zero external `libz` linkage.
- **Deadlock-free deterministic pipeline:** bounded crossbeam channel pipeline with ordered chunk emission (`-z 1` and `-z 16` outputs are 100% byte-identical) and fast fail-stop teardown on malformed FASTQ/FASTA or corrupt `.fmi`/`.gz`.
- **Single-binary multi-call CLI with pure `ldd`:** dynamically links only `libc`, `libm`, and `libgcc_s`.

---

## Matched Benchmarks

Measured head-to-head against stock Kaiju on an AMD EPYC 7452 CPU (AVX2 backend), **median of 3 runs**, using a realistic bacterial/archaeal RefSeq protein database (**31,758 proteins, 10,000,189 residues**) with full NCBI taxonomy (`nodes.dmp` 117 MB, `names.dmp` 151 MB) and **250,000 Illumina 150 bp** single-end and paired-end reads:

```text
Workload                        Threads  Stock Wall  Fast Wall  Speedup  Stock RSS   Fast RSS    Parity
------------------------------  -------  ----------  ---------  -------  ----------  ----------  ------------------
SE MEM (-a mem)                      1t     19.74 s     3.07 s    6.42x   89.8 MiB    76.2 MiB   100% byte-exact
SE MEM (-a mem)                     16t      2.09 s     0.32 s    6.49x   89.9 MiB    95.6 MiB   100% exact (-z1==16)
SE Greedy (-a greedy -e 3)           1t     19.19 s     3.99 s    4.81x   89.9 MiB    76.2 MiB   100% byte-exact
SE Greedy (-a greedy -e 3)          16t      2.25 s     0.33 s    6.76x   88.9 MiB    96.7 MiB   100% exact (-z1==16)
PE Greedy+SEG (-e 3 -x)              1t     49.18 s     7.98 s    6.17x   88.9 MiB    76.2 MiB   100% byte-exact
PE Greedy+SEG (-e 3 -x)             16t      4.39 s     0.63 s    6.95x   89.8 MiB    96.1 MiB   100% exact (-z1==16)
mkbwt + mkfmi                        1t      2.90 s     1.00 s    2.91x   28.6 MiB    63.1 MiB   Bidir .fmi exact
mkbwt + mkfmi                       16t      1.18 s     0.27 s    4.38x   48.6 MiB    65.1 MiB   Bidir .fmi exact
kaijuReport (-r species)             1t      3.02 s     0.38 s    7.89x  411.8 MiB    17.2 MiB   100% byte-exact
addTaxonNames (-p)                   1t      2.78 s     0.36 s    7.81x  411.8 MiB    17.2 MiB   100% byte-exact
```

---

## v0.2.0 Upgrade Notes & Measured Delta

- **Non-blocking buffer recycling:** bounded `try_send` recycle pools reuse `ReadChunk` and output `Vec<u8>` buffers across multi-threaded workers (single-chunk reuse in `-z 1`), cutting allocator contention and peak RSS with zero deadlock risk.
- **SIMD & FM-index polish:** switched BWT block loads to unaligned `_mm512_loadu_si512` / `_mm256_loadu_si256` (zero aligned ZMM ops), added a single-lookup same-block cross-half path in `kaiju_update_si_inline`, and added SA checkpoint prefetching in `kaiju_fmi_get_suffix_batch`.
- **Zero-alloc hot paths & hygiene:** removed `clone()` per protein fragment, replaced `File::open` double-open with `seek(0)`, used `resize` + slice zip in `translate_to_nums`, used `extend_from_slice` in `classify_mem`, and cleared all `cargo clippy --all-targets` errors (0 compiler warnings).

Interleaved **median of 3 runs** on a synthetic 15,000-protein (~4.5M AA) RefSeq-like database with **400,000 Illumina 150 bp** reads (x86_64 AVX2 backend):

```text
Workload               Threads  v0.1.0 Wall  v0.2.0 Wall  Speedup  v0.1.0 RSS  v0.2.0 RSS  Parity
---------------------  -------  -----------  -----------  -------  ----------  ----------  ------------------
SE MEM (400k reads)         1t      1.652 s      1.627 s    1.02x    50.0 MiB    50.0 MiB  100% byte-exact
SE MEM (400k reads)         8t      0.338 s      0.259 s    1.31x    47.0 MiB    48.0 MiB  100% byte-exact
SE MEM (400k reads)        16t      0.249 s      0.239 s    1.04x    48.0 MiB    47.0 MiB  100% exact (1t==16t)
SE Greedy -e 3 (400k)       1t      2.046 s      2.009 s    1.02x    50.0 MiB    50.0 MiB  100% byte-exact
SE Greedy -e 3 (400k)       8t      0.426 s      0.389 s    1.09x    48.0 MiB    47.0 MiB  100% byte-exact
PE Greedy+SEG (400k)        8t      0.976 s      0.966 s    1.01x    49.7 MiB    49.7 MiB  100% byte-exact
PE Greedy+SEG (400k)       16t      0.510 s      0.543 s    0.94x    57.8 MiB    54.8 MiB  100% exact (1t==16t)
mkbwt + mkfmi              16t      0.122 s      0.112 s    1.09x    32.6 MiB    32.6 MiB  Bidir .fmi exact
```

---

## Parity & Compatibility Matrix

All 36 automated parity checks + verbose and oversubscription gates pass 100% byte-exact against stock Kaiju:

| Check | Status |
|---|---|
| Bidirectional `.fmi` interop: `kaiju-fast mkbwt/mkfmi` → stock `kaiju` | 100% byte-exact |
| Bidirectional `.fmi` interop: stock `mkbwt/mkfmi` → `kaiju-fast` | 100% byte-exact |
| SE MEM (`-a mem`), SE MEM+SEG (`-x`) | 100% byte-exact |
| SE Greedy (`-a greedy -e 3 -s 65`), SE Greedy+SEG (`-x`) | 100% byte-exact |
| PE MEM (`-i/-j`), PE Greedy (`-e 3`), PE Greedy+SEG (`-e 3 -x`) | 100% byte-exact |
| Protein mode (`-p`) MEM & Greedy | 100% byte-exact |
| Verbose output (`-v`) | 100% byte-exact |
| Native `.fastq.gz` vs plain FASTQ | 100% byte-exact |
| Determinism (`-z 1` vs `-z 16`) | 100% byte-exact |
| `kaijup` (MEM & Greedy+SEG) and `kaijux` (SE MEM & PE Greedy+SEG) | 100% byte-exact |
| `kaijuReport` (`phylum`, `genus`, `species`, `-u -m 0.5`) | 100% byte-exact |
| `addTaxonNames` (default, `-p -u`, `-r`) | 100% byte-exact |
| `mergeOutputs` (`-c 1`, `-c 2`, `-c lca`) | 100% byte-exact |
| Variable-length `L → L-2` & `Q=10` (`'+'`) FASTQ regression | Pass |
| MT malformed FASTQ/FASTA & corrupt `.fmi`/`.gz` fail-fast (`-z 2`, `-z 4`) | Pass (`<2s`, zero deadlock) |
| Oversubscription stress (`taskset -c 0 ... -z 8`) | Pass (`0.39s`, zero livelock) |

---

## Drop-In Usage

`kaiju-fast` is a single multi-call binary. Invoke it directly via subcommand (`kaiju-fast <cmd> ...`) or via symlinks named `kaiju`, `kaijup`, `kaijux`, `mkbwt`, `mkfmi`, `kaijuReport`, `addTaxonNames`, or `mergeOutputs` (with optional `-fast`/`_fast` suffix):

```bash
# Build FM-index (100% compatible with stock Kaiju)
mkbwt -n 16 -a ACDEFGHIKLMNPQRSTVWY -o kaiju_db proteins.faa
mkfmi kaiju_db

# Single-end MEM or Greedy classification (plain or .gz FASTA/FASTQ)
kaiju -t nodes.dmp -f kaiju_db.fmi -i reads.fastq.gz -z 16 -o kaiju.out
kaiju -t nodes.dmp -f kaiju_db.fmi -i reads.fastq.gz -a greedy -e 3 -x -z 16 -o kaiju.out

# Paired-end classification
kaiju -t nodes.dmp -f kaiju_db.fmi -i R1.fastq.gz -j R2.fastq.gz -a greedy -e 3 -x -z 16 -o kaiju_pe.out

# Protein classification & sequence-ID modes
kaijup -f kaiju_db.fmi -i proteins.faa -z 16 -o kaijup.out
kaijux -f kaiju_db.fmi -i reads.fastq.gz -z 16 -o kaijux.out

# Reporting, lineage annotation, and output merging
kaijuReport -t nodes.dmp -n names.dmp -i kaiju.out -o kaiju.report -r species
addTaxonNames -t nodes.dmp -n names.dmp -i kaiju.out -p -o kaiju.names.out
mergeOutputs -i out1.tsv -j out2.tsv -c lca -t nodes.dmp -o merged.tsv
```

---

## Build & Test

Requires a Rust toolchain (edition 2021) and a C11 compiler (`gcc` or `clang`). No external C libraries are needed:

```bash
cargo build --release
cargo test --release
./target/release/kaiju-fast --version
```

---

## License

Copyright (c) 2026 jsaldk. Licensed under the GNU General Public License v3.0 or later (`GPL-3.0-or-later`). See [LICENSE](LICENSE).
