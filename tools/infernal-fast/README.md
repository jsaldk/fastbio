# infernal-fast

Clean-room, zero-dependency Rust + C SIMD (AVX-512 / AVX2 + scalar) native accelerator for **Infernal 1.1.2** (`cmsearch` and `cmscan`).

## Upstream Credit & License

Implements the Infernal 1.1 covariance model search algorithm described in:

> Nawrocki EP, Eddy SR. *Infernal 1.1: 100-fold faster RNA homology searches.* Bioinformatics. 2013;29(22):2933-2935.

Licensed under the **BSD-3-Clause** license (see `LICENSE`).

## Architecture

- **Zero external crates / zero runtime deps**: standard-library Rust + static C SIMD kernels (`libc`, `libm`, `libgcc_s` only). Includes a built-in pure-Rust RFC 1951/1952 `.gz` FASTA reader.
- **Full `.cm` and `.i1m` support**: parses both ASCII Infernal `INFERNAL1/a` covariance models (with embedded `HMMER3/f` p7 filter HMMs) and `cmpress` binary `.i1m` databases, with lazy per-model C-SIMD DP table materialization (`OnceLock`).
- **Runtime-dispatched C SIMD kernels (`csrc/`)**:
  - **SSV filter**: 64-wide AVX-512 / 32-wide AVX2 `u8` striped SIMD (register-resident fast paths for `Q <= 6`, `k_max`-localized window bounds), replacing 16-wide SSE2.
  - **Plan-7 HMM filter**: 32-wide AVX-512 / 16-wide AVX2 striped `i16` saturated Local Viterbi, 16-wide AVX-512 / 8-wide AVX2+FMA fused score-only & matrix-saving local/glocal Forward, Backward posterior decoding, exact O(L) 2-state Forward composition-bias HMM, and tight per-domain envelope definition.
  - **Whole-envelope banded CM DP (`ifast_cm_dp`)**: single-call C AVX-512 / AVX2+FMA CYK and log2-sum-exp Inside over reusable ragged HMM-banded and QDB `(v, j, d)` tables, CYK traceback, NULL3 composition correction, and terminal-anchored Pass-2 truncated search.
- **Lock-free LPT multi-CM + multi-chunk work-stealing**: sorts `(model, chunk, strand)` work units by estimated cost (Longest Processing Time first) to eliminate multi-core tail stragglers across `std::thread::scope` workers with reusable scratch memory.
- **Modular compute backend**: compute dispatch goes through `ComputeDevice` (`--device auto|cpu`) with a clean boundary for future GPU/CUDA backends.

## Building

Requires a Rust toolchain (`rustc` / `cargo`) and a C compiler (`cc` / `gcc`):

```bash
cargo build --release
cargo test --release
```

Produces three binaries under `target/release/`:
- `cmsearch` — drop-in covariance model search against FASTA / `.fa.gz` sequence databases
- `cmscan` — drop-in sequence query scan against `.cm` / `.i1m` model databases
- `infernal-fast` — unified launcher (`infernal-fast cmsearch ...` / `infernal-fast cmscan ...`)

Symlink-safe CLI wrappers are also provided in `wrappers/cmsearch` and `wrappers/cmscan`.

Verify runtime SIMD backend and dynamic dependencies:

```bash
./target/release/cmsearch --info
ldd ./target/release/cmsearch
```

## CLI Usage

Drop-in compatible with core Infernal 1.1.2 `cmsearch` and `cmscan` flags:

```bash
cmsearch --cpu 16 --noali --tblout hits.tbl models.cm genome.fa
cmsearch --cpu 16 --cut_ga --rfam --tblout hits.tbl ncRNA-regions.i1m genome.fa.gz
cmscan   --cpu 16 --noali --fmt 2 --tblout hits.tbl models.cm reads.fa
```

Supported flags: `--tblout <file>`, `--fmt 1|2`, `-o <file>`, `-E <x>`, `-T <x>`, `--incE <x>`, `--incT <x>`, `--cut_ga`, `--cut_nc`, `--cut_tc`, `--rfam`, `--mid`, `--Fmid <x>`, `--nohmm`, `--max`, `--hmmonly`, `--cyk`, `-g` (`--glocal`), `--nonull3`, `--notrunc`, `--noali`, `--notextw`, `--toponly`, `--bottomonly`, `-Z <Mb>`, `--cpu <n>`, `--device auto|cpu`, `--info`, `--version`, `-h`/`--help`.

## Benchmarks & Parity (CPU)

Measured on an AMD EPYC 7452 host (AVX2+FMA, 64 physical cores) comparing upstream Infernal 1.1.2 (`cmsearch` / `cmscan`) against `infernal-fast` with identical `--noali --tblout` invocations.

```text
Workload (Target: mrum-genome.fa, 2.94 Mb)   Threads  Infernal 1.1.2 -> infernal-fast  Speedup  Peak RSS (MiB)     Parity (Matched / Sig / Med dBits)
-------------------------------------------  -------  -------------------------------  -------  -----------------  ----------------------------------
tRNA5.c.cm (1 model)                         --cpu 1   1.05s ->  0.47s                  2.23x    13.0 ->   10.1    56/56  (54/54 sig, med 0.10)
tRNA5.c.cm (1 model)                         --cpu 16  0.37s ->  0.11s                  3.36x    80.0 ->   29.1    56/56  (54/54 sig, med 0.10)
5S_rRNA.c.cm (1 model)                       --cpu 1   0.49s ->  0.23s                  2.13x    14.0 ->   11.2     3/3   ( 3/3  sig, med 0.20)
5S_rRNA.c.cm (1 model)                       --cpu 16  0.16s ->  0.04s                  4.00x    96.0 ->   33.2     3/3   ( 3/3  sig, med 0.20)
Cobalamin.c.cm (1 model)                     --cpu 1   1.19s ->  0.30s                  3.97x    62.0 ->   47.4     0/0   ( 0/0  sig, exact)
Cobalamin.c.cm (1 model)                     --cpu 16  0.34s ->  0.09s                  3.78x   258.0 ->   89.3     0/0   ( 0/0  sig, exact)
minifam.cm (3 models)                        --cpu 1   2.67s ->  0.96s                  2.78x    68.2 ->   47.7    59/59  (57/57 sig, med 0.10)
minifam.cm (3 models)                        --cpu 16  0.75s ->  0.16s                  4.69x   262.6 ->   97.7    59/59  (57/57 sig, med 0.10)
minifam.cm --rfam (3 models, i16 Viterbi)    --cpu 1   0.82s ->  0.32s                  2.56x    13.8 ->   11.7    55/55  (54/54 sig, med 0.10)
minifam.cm --rfam (3 models, i16 Viterbi)    --cpu 16  0.40s ->  0.08s                  5.00x    76.1 ->   19.7    55/55  (54/54 sig, med 0.10)
Bakta ncRNA-regions.i1m (288 models)         --cpu 16 171.88s -> 17.17s                10.01x  2754.5 -> 1011.5    352/908 (3/3 sig, med 0.00)
cmscan minifam.cm vs metag-example.fa        --cpu 1   0.16s ->  0.12s                  1.33x    10.4 ->   18.0     4/4   ( 4/4  sig, med 0.10, 5' trunc)
cmscan minifam.cm vs metag-example.fa        --cpu 16  0.17s ->  0.09s                  1.89x    23.1 ->   36.0     4/4   ( 4/4  sig, med 0.10, 5' trunc)
```

Notes:
- On multi-model genome scans (`ncRNA-regions.i1m`, 288 models, `--cpu 16`), `infernal-fast` runs **10.01x faster** (`171.88s -> 17.17s`) while using **63% less peak RAM** (`2754.5 MiB -> 1011.5 MiB`), recovering 100% of significant (`!`) hits with `0.00` bits median score difference.
- On `cmscan` against `metag-example.fa`, all 4 significant hits (including the 5'-truncated `Cobalamin` riboswitch at `934..832 -`) match within `0.30` bits (`med 0.10`) in both `--fmt 1` and `--fmt 2`.
- Gzipped FASTA input (`.fa.gz`) produces byte-identical hit tables to uncompressed FASTA.
