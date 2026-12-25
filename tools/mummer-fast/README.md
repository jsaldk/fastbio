# mummer-fast

`mummer-fast` v0.2.0 is a clean-room Rust + C11 SIMD (runtime AVX-512 / AVX2 / scalar dispatch) + Rayon multi-threaded drop-in replacement for MUMmer 3.22 (`mummer`, `nucmer` 3.07, `delta-filter`, `show-coords`, and `show-snps`).

It ships as a single stripped multi-call ELF binary (~946 KiB, linking only `libc`, `libgcc_s`, and `ld-linux`) with zero Perl runtime dependencies and identical upstream CLI syntax via `argv[0]` symlink dispatch or explicit subcommand invocation.

## Highlights

- **Single native pipeline for `nucmer`**: replaces `prenuc + mummer + mgaps + postnuc` Perl/C++ chaining with one parallel Rust + C11 SIMD executable emitting standard MUMmer 3 `.delta` files with full bidirectional interoperability.
- **Parallel suffix index + 16-mer Bloom prefilter**: rolling 15-bit order-preserving 5-byte MSD radix partitioning with branchless LUTs, `u32` scatter cursors, hoisted per-thread bucket sort scratch buffers (SA-IS fallback for extreme tandem repeats), parallel Kasai LCP, BWT, LCP-accelerated 10-mer SA bucket table, and an L3-resident 4 MiB 16-mer Bloom filter built with cache-line-friendly test-and-set.
- **Runtime SIMD dispatch (`csrc/simd_kernels.c`)**: AVX-512, AVX2, and portable scalar kernels (unaligned loads/stores only) for forward and reverse LCP extension, mismatch counting, reverse-complement, ASCII case conversion, and banded affine-gap alignment rows, plus inline first-byte fast-path checks and SIMD `memchr` newline scanning for FASTA and `.delta` parsing.
- **Hoisted DP scratch & raw-byte output**: reusable `GapScratch` buffers across `nucmer` gap/extension alignment, compact `i16`/`i32` coverage arrays in `show-snps`, and buffered raw-byte integer formatting for `.delta`, `mummer`, and `show-snps -T` output.
- **Strict determinism**: `-t 1` and `-t 16` produce byte-exact identical MD5 hashes across `nucmer`, `mummer`, `delta-filter`, `show-coords`, and `show-snps`.

## Supported Commands & CLI Dispatch

Invoke via multi-call symlink (`mummer`, `nucmer`, `delta-filter`, `show-coords`, `show-snps`, with optional `-fast` / `_fast` suffix) or subcommand (`mummer-fast <command> ...`):

```bash
nucmer -p out -t 16 ref.fa qry.fa
mummer -mum -b -c -t 16 ref.fa qry.fa > matches.mums
delta-filter -1 out.delta > out.1.delta
show-coords -rclT out.1.delta > out.coords
show-snps -ClrT -t 16 out.1.delta > out.snps
```

## Benchmarks (CPU, 5 Mb Multi-Contig Microbial Genome Pair)

Measured as median of 3 runs on a 64-core AMD EPYC 7452 Linux host (5.00 Mb reference vs 5.00 Mb query across 5 contigs with 1% SNPs, 0.1% indels, a 400 kb inversion, a contig translocation, and shared 1.5 kb / 1.0 kb IS repeats). Wall-clock time and Peak RSS measured via `/usr/bin/time -v`.

```text
Command              | Stock 3.22 | Fast (1t) | Fast (16t) | Speedup (1t) | Speedup (16t) | Peak RSS (Stock -> 16t)
---------------------+------------+-----------+------------+--------------+---------------+------------------------
nucmer (default)     |    10.334s |    4.308s |     0.553s |        2.40x |        18.70x |   82.0 MiB -> 110.1 MiB
nucmer --maxmatch    |     9.515s |    4.524s |     0.618s |        2.10x |        15.40x |   81.0 MiB -> 111.1 MiB
mummer -mum -b -c    |     8.938s |    3.259s |     0.623s |        2.74x |        14.36x |   82.0 MiB -> 106.1 MiB
delta-filter -1      |     0.007s |    0.006s |     0.006s |        1.19x |         1.19x |    3.0 MiB ->   2.0 MiB
show-coords -rclT    |     0.005s |    0.005s |     0.005s |        0.90x |         0.90x |    3.0 MiB ->   2.0 MiB
show-snps -ClrT      |     0.413s |    0.162s |     0.149s |        2.55x |         2.77x |   28.1 MiB ->  67.2 MiB
```

Note: `delta-filter` and `show-coords` run single-threaded without initializing a thread pool; on this 9-block `.delta` file, runtime is dominated by ~5 ms process startup.

### v0.1.0 -> v0.2.0 Optimization Results (CPU, 5 Mb Synthetic Microbial Pair)

Measured as median of 3 runs on a 128-thread AMD EPYC 7452 Linux host (5.00 Mb reference vs 5.00 Mb query, 5 contigs, 1% SNPs, 0.1% indels, 400 kb inversion, contig translocation, shared 1.5 kb / 1.0 kb IS repeats). Wall-clock time and Peak RSS via `/usr/bin/time -v`.

```text
Command               |  v0.1.0 |  v0.2.0 | Speedup | Peak RSS (v0.1 -> v0.2) | Parity
----------------------+---------+---------+---------+-------------------------+-------
nucmer (1t)           |  2.510s |  2.520s |   1.00x |  105.0 -> 106.0 MiB     | EXACT
nucmer (8t)           |  0.540s |  0.470s |   1.15x |  105.0 -> 106.0 MiB     | EXACT
nucmer (16t)          |  0.400s |  0.310s |   1.29x |  104.2 -> 108.2 MiB     | EXACT
nucmer --maxmatch 1t  |  2.470s |  2.160s |   1.14x |  105.0 -> 106.0 MiB     | EXACT
nucmer --maxmatch 8t  |  0.470s |  0.460s |   1.02x |  105.0 -> 107.0 MiB     | EXACT
nucmer --maxmatch 16t |  0.380s |  0.350s |   1.09x |  105.2 -> 108.2 MiB     | EXACT
mummer -mum -b -c 1t  |  2.470s |  2.210s |   1.12x |  100.0 -> 101.0 MiB     | EXACT
mummer -mum -b -c 8t  |  0.630s |  0.550s |   1.15x |  106.0 -> 109.0 MiB     | EXACT
mummer -mum -b -c 16t |  0.410s |  0.310s |   1.32x |  101.2 -> 103.2 MiB     | EXACT
delta-filter -1       |  0.000s |  0.000s |       - |    1.0 ->   2.0 MiB     | EXACT
show-coords -rclT     |  0.000s |  0.000s |       - |    1.0 ->   2.0 MiB     | EXACT
show-snps -ClrT 1t    |  0.120s |  0.080s |   1.50x |   64.1 ->  45.1 MiB     | EXACT
show-snps -ClrT 8t    |  0.100s |  0.060s |   1.67x |   64.2 ->  46.2 MiB     | EXACT
show-snps -ClrT 16t   |  0.110s |  0.060s |   1.83x |   65.2 ->  44.2 MiB     | EXACT
```

## Parity Verification vs MUMmer 3.22

- **`mummer`** (`default`, `-mum`, `-mumreference -b -c -L`, `-maxmatch -b -c -n`, `-r -F -l 25`, `-mum -b -s -l 40`, plus 5 Mb `-mum -b -c` 44,225-line output): **100% byte-exact `cmp -s`** vs stock MUMmer 3.22.
- **`delta-filter`** (`-1`, `-m`, `-q`, `-r`, `-g`, `-i 95 -l 500`, `-1 -i 95 -l 500`, `-r -o 20`, `-u 50`, plus 5 Mb `-1`): **100% byte-exact `cmp -s`** on stock `.delta` files.
- **`show-coords`** (`default`, `-rcl`, `-T -H -r -c -l`, `-q`, `-I 95 -L 500`, `-o`, `-o -d -c -l`, `-b`, `-g -r`, plus 5 Mb `-rclT`): **100% byte-exact `cmp -s`** on stock `.delta` files.
- **`show-snps`** (`default`, `-Clr`, `-CT`, `-CI`, `-CH`, `-x 5`, `-q`, `-ClrT`, `-x 8 -q -I -l`, `-S`, plus 5 Mb `-ClrT`): **100% byte-exact `cmp -s`** on stock `.delta` files.
- **`nucmer`** (`--mumreference`, `--maxmatch`, `--mum`, `-f`, `-r`, `--coords`): full bidirectional `.delta` interop with stock `delta-filter` / `show-coords` / `show-snps`; **99.990% SNP recall / 99.996% SNP precision** (50,061 / 50,066 exact matches on the 5 Mb pair); `-t 1 == -t 16` byte-exact MD5.
- **Robustness**: clean non-zero fail-fast (`<2s`, zero panic/deadlock) across missing/empty/malformed FASTA and truncated/invalid `.delta` inputs at `-t 2` and `-t 4`; verified oversubscription smoke (`taskset -c 0 ... -t 8`).

## Building

```bash
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
```

## License

MIT License. See [LICENSE](LICENSE).
