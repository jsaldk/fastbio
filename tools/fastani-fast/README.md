# fastani-fast

> **Original Tool:** [FastANI](https://github.com/ParBLiSS/FastANI) v1.33
> **Original Authors:** Chirag Jain, Luis M. Rodriguez-R, Adam M. Phillippy, Konstantinos T. Konstantinidis, and Srinivas Aluru
> **Paper:** Jain, C., Rodriguez-R, L.M., Phillippy, A.M. et al. *High throughput ANI analysis of 90K prokaryotic genomes reveals clear species boundaries.* Nature Communications **9**, 5114 (2018). <https://doi.org/10.1038/s41467-018-07641-9>
> **Upstream License:** Apache-2.0
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their paper!*

Clean-room, zero-dependency, drop-in Rust + C11 SIMD (`AVX-512` / `AVX2` / scalar runtime dispatch) replacement for **FastANI v1.33** for whole-genome Average Nucleotide Identity (ANI).

## Why It Is Faster

- **Exact bit-identical winnowed MinHash sketching with runtime SIMD dispatch:** Single-pass `AVX-512` / `AVX2` / scalar uppercase normalization + reverse-complement generation, 8-way `AVX-512DQ` / 4-way ILP `MurmurHash3_x64_128` (seed `42`), and L2-cache-hot 192 KiB chunked streaming sketching (each unique genome file is parsed and hashed only once even in all-vs-all runs).
- **64-shard parallel L2-cached CSR minimizer index:** Replaces `std::unordered_map` pointer chasing with 64 cache-resident open-addressed hash shards and flat contiguous posting lists automatically ordered by `(seq_id, pos)`.
- **O(1) amortized sliding-`k` L2 bottom-`s` refinement:** Replaces red-black tree (`std::map`) insertions/deletions with exact O(1) rank-threshold maintenance, fast-reject `hash > q_max` filtering, a dedicated single-window `peak_pos` seed evaluator, software-prefetched shard lookups, and zero-alloc reciprocal filtering.
- **Branch-predictable block prefix/suffix winnowing & edge-only query reuse:** Eliminates monotonic-deque unpredictable branch stalls during winnowing and reuses interior reference minimizers directly when both reference and query sketches are needed (100% bit-identical to full fragment winnowing).
- **Zero-copy chunked FASTA parsing & zero-alloc output formatting:** Streams FASTA lines directly from `fill_buf()` into pre-allocated genome buffers and formats ANI values with a stack buffer.
- **Zero external shared library dependencies:** Pure-Rust `flate2` (`zlib-rs`) for `.gz` FASTA/FASTQ and pure-Rust statistical bounds (zero `libgsl`, `libopenblas`, `libz`, `libstdc++`, or `libgomp` dependencies — `ldd` shows only `libc`, `libm`, `libgcc_s`, and `ld-linux`).
- **Deterministic & deadlock-free:** Bit-for-bit identical output across `-t 1` and `-t N`, and immediate error propagation on malformed or missing inputs under multi-threading.

## Benchmarks (CPU, Before -> After)

Measured on a 16-genome realistic synthetic bacterial cohort (~3.5 Mbp each, 56 Mbp total, spanning 82%–100% ANI with indels, inversions, multi-contig assemblies, `.fna.gz`, and unrelated <75% negative controls; median of 3 interleaved runs on AMD EPYC 7452 AVX2):

```
Workload                | Mode | Orig FastANI v1.33      | fastani-fast            | Speedup | Parity (vs FastANI v1.33)
------------------------+------+-------------------------+-------------------------+---------+-------------------------------------------
16x16 all-vs-all (256p) | 1t   | 47.96 s (367.4 MiB RSS) |  6.44 s (247.7 MiB RSS) |   7.45x | 156/156 pairs, mean |dANI|=0.020%, 1t==16t
16x16 all-vs-all (256p) | 16t  |  7.40 s (547.5 MiB RSS) |  0.59 s (246.8 MiB RSS) |  12.54x | 156/156 pairs, mean |dANI|=0.020%, 1t==16t
16x16 all-vs-all (256p) | 16/1 | 47.96 s (1t upstream)   |  0.59 s (16t fast)      |  81.29x | 0 NA matrix mismatches, 0 total_frags diff
1-vs-16 one-to-many     | 1t   |  9.61 s (366.7 MiB RSS) |  1.97 s (234.0 MiB RSS) |   4.88x | 12/12 pairs, mean |dANI|=0.015%, max 0.047%
1-vs-16 one-to-many     | 16t  |  1.25 s (491.2 MiB RSS) |  0.28 s (225.5 MiB RSS) |   4.46x | 12/12 pairs, mean |dANI|=0.015%, max 0.047%
```

Parity breakdown by ANI band (16x16 cohort, 156 reported pairs, 100 negative controls rejected identically):

```
ANI Band | Pairs | Mean |dANI| | Max |dANI| | total_frags mismatch
---------+-------+-------------+------------+---------------------
99–100%  |    16 |     0.0065% |    0.0072% |                    0
95–99%   |    20 |     0.0059% |    0.0125% |                    0
90–95%   |    32 |     0.0118% |    0.0302% |                    0
85–90%   |    32 |     0.0271% |    0.0898% |                    0
80–85%   |    24 |     0.0314% |    0.0686% |                    0
<80%     |    32 |     0.0297% |    0.0817% |                    0
```

### v0.1.0 -> v0.2.0 Optimization Pass (CPU, Interleaved 5-Run Median)

Measured on a 16-genome synthetic bacterial cohort (3.5 Mbp each, 56 Mbp total, 82%–100% ANI with indels, multi-contig assemblies, `.fa.gz`, and 4 unrelated negative controls; median of 5 interleaved runs on AMD EPYC 7452 AVX2; 100% byte-for-byte identical output across all modes and thread counts):

```
Workload    | v0.1.0 (sketch / map / RSS)          | v0.2.0 (sketch / map / RSS)          | Wall Speedup | Sketch | Map
------------+--------------------------------------+--------------------------------------+--------------+--------+------
1-vs-16 1t  | 1.894 s (1.591 / 0.182 / 219.1 MiB)  | 1.539 s (1.268 / 0.173 / 232.4 MiB)  |        1.23x |  1.25x | 1.05x
1-vs-16 8t  | 0.397 s (0.303 / 0.032 / 227.0 MiB)  | 0.305 s (0.212 / 0.029 / 231.5 MiB)  |        1.30x |  1.43x | 1.10x
1-vs-16 16t | 0.290 s (0.211 / 0.020 / 227.4 MiB)  | 0.209 s (0.135 / 0.018 / 223.6 MiB)  |        1.38x |  1.56x | 1.11x
16x16 1t    | 4.522 s (2.153 / 2.272 / 249.1 MiB)  | 3.553 s (1.339 / 2.106 / 247.6 MiB)  |        1.27x |  1.61x | 1.08x
16x16 8t    | 0.857 s (0.348 / 0.364 / 246.8 MiB)  | 0.644 s (0.215 / 0.328 / 246.0 MiB)  |        1.33x |  1.62x | 1.11x
16x16 16t   | 0.495 s (0.224 / 0.193 / 245.3 MiB)  | 0.421 s (0.162 / 0.171 / 243.6 MiB)  |        1.18x |  1.38x | 1.13x
```

## Drop-In Usage

Identical CLI syntax, tab-separated output (`query\tref\tANI\tmapped_frags\ttotal_frags`), `.matrix` lower-triangular PHYLIP output, and `.visual` 12-column mapping output to FastANI v1.33:

```bash
# Single genome pair with visualization output
fastani-fast -q genome1.fa -r genome2.fa -o ani.txt --visualize

# One-to-many
fastani-fast -q query.fa.gz --rl ref_list.txt -o ani.txt -t 16

# Many-to-many all-vs-all with PHYLIP lower-triangular ANI matrix
fastani-fast --ql genomes.txt --rl genomes.txt -o ani.txt --matrix -t 16

# Custom k-mer, fragment length, and minFraction
fastani-fast -q g1.fq.gz -r g2.fa.gz -k 16 --fragLen 3000 --minFraction 0.2 -o ani.txt
```

The drop-in wrapper `wrappers/fastANI` resolves symlinks safely via `readlink -f` and forwards all arguments directly to `fastani-fast`.

## Requirements & Build

- Rust toolchain (`cargo`, `rustc` 1.75+)
- C11 compiler (`cc` / `gcc` / `clang`) and `ar`
- No external C libraries required (`libgsl`, `zlib`, `OpenBLAS`, and `OpenMP` are **not** needed)

```bash
cargo build --release
cargo test --release
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
