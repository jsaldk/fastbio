# infernal-fast (v0.3.0)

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

Measured on an AMD EPYC 7452 host (AVX2+FMA, median of 3 runs) comparing upstream Infernal 1.1.2 (`cmsearch` / `cmscan`) against `infernal-fast` v0.2.0 and v0.3.0 with identical `--tblout` invocations.

```text
Workload (Target: mrum-genome.fa, 2.94 Mb)   Threads  Infernal 1.1.2 -> v0.2.0 -> v0.3.0   Speedup  Peak RSS (MiB)     Parity / Notes
-------------------------------------------  -------  -----------------------------------  -------  -----------------  --------------------------------
minifam.cm (3 models)                        --cpu 1   2.66s -> 0.91s -> 0.76s              3.50x    68.8 ->  45.8     61/59 hits, 100% sig, 1t==8t==16t
minifam.cm (3 models)                        --cpu 8   0.75s -> 0.18s -> 0.14s              5.36x   228.1 ->  65.8     61/59 hits, 100% sig, 1t==8t==16t
minifam.cm (3 models)                        --cpu 16  0.72s -> 0.13s -> 0.12s              6.00x   264.2 ->  81.7     61/59 hits, 100% sig, 1t==8t==16t
minifam.cm --rfam (3 models, i16 Viterbi)    --cpu 1   0.79s -> 0.34s -> 0.26s              3.04x    13.8 ->  10.8     57/55 hits, 54/54 tRNA ok
minifam.cm --rfam (3 models, i16 Viterbi)    --cpu 8   0.35s -> 0.09s -> 0.07s              5.00x    43.2 ->  15.8     57/55 hits, 54/54 tRNA ok
minifam.cm --rfam (3 models, i16 Viterbi)    --cpu 16  0.41s -> 0.11s -> 0.06s              6.83x    76.1 ->  16.8     57/55 hits, 54/54 tRNA ok
cmscan minifam.cm vs metag-example.fa        --cpu 1   0.15s -> 0.11s -> 0.10s              1.50x    12.2 ->  18.0      4/4  hits, 100% sig, 1t==8t==16t
cmscan minifam.cm vs metag-example.fa        --cpu 8   0.14s -> 0.08s -> 0.07s              2.00x    17.3 ->  37.0      4/4  hits, 100% sig, 1t==8t==16t
cmscan minifam.cm vs metag-example.fa        --cpu 16  0.16s -> 0.08s -> 0.07s              2.29x    24.9 ->  36.0      4/4  hits, 100% sig, 1t==8t==16t
```

### What changed in v0.3.0

- **Tighter L2-friendly HMM-banded CM envelopes (`src/hmm_filter.rs`, `src/cm_dp.rs`)**: tuned `band_pad=2` and `max_col_band=20` (still covering the full 99.99% posterior tail), and removed redundant `+/-1` padding in `StateBands::rebuild`, cutting CM DP time by ~38-41% and peak RSS by 15-29% with 100% significant-hit parity (`54/54` `--rfam` tRNA hits including `NC_013790.1 361222..361150 (-)` at 39.9 bits).
- **Division-free CM Inside & SSE tail (`csrc/cm_avx2.c`, `csrc/cm_avx512.c`, `csrc/cm_dp_body.inc`)**: replaced `vdivps` in `fast_log2_1p` with reciprocal + 1 Newton-Raphson refinement, added a 4-lane SSE tail to `cm_inside_relax_inline_avx2`, replaced libm `log2f`/`exp2f` in `CM_LOG2_SUM_EXP_S` with the matching polynomial, and hoisted `bands->rows` with `__restrict__`.
- **Plan-7 Forward pointer & rescale cleanup (`csrc/hmm_avx2.c`, `csrc/hmm_avx512.c`)**: added `__restrict__` local pointers and hoisted scalar transition constants in the inner DP loop, and widened score-only rescale cadence from every 32 to every 64 rows.

### What changed in v0.2.0

- **Zero compiler/clippy warnings**: `cargo clippy --all-targets -- -D warnings` passes cleanly (grouped `CmScoreOpts`, `Default` impls for scratch buffers, `div_ceil`, idiomatic iterators).
- **Banded CM DP & Inside tail speedup (`csrc/cm_dp_body.inc`, `csrc/cm_avx2.c`)**: hoisted active child transitions `(jmin, jmax, state_row_base, tsc)` out of the inner `j` loop; replaced libm `log2f`/`exp2f` in narrow-band AVX2 Inside tails with the matching fast minimax/atanh polynomial; added 4-lane SSE tail to `cm_add_const_inline_avx2`.
- **Plan-7 local Forward speedup (`csrc/hmm_avx2.c`, `csrc/hmm_avx512.c`)**: skipped lazy-D carry sweeps when `dc[0]` carry is below threshold; widened score-only rescale cadence from every 16 to every 32 rows; switched remaining internal AVX-512 Viterbi loads to `_mm512_loadu_ps`.
- **Pass-2 truncated DP buffer reuse (`src/cm_dp.rs`, `src/cm_model.rs`)**: cached `mp_left_sc`/`mp_right_sc` in `CmDpCache`, reused `CmScratch.trunc` across calls, and hoisted `l_jmin`/`l_jmax`/`l_base` in `run_3p_trunc_dp`.
- **Deterministic tie-breaking (`src/pipeline.rs`)**: added `(model_idx, seq_idx, strand, seq_from, seq_to)` tie-breakers to raw and final hit sorts.

Notes:
- On multi-model genome scans (`ncRNA-regions.i1m`, 288 models, `--cpu 16`), `infernal-fast` runs **10.01x faster** (`171.88s -> 17.17s`) while using **63% less peak RAM** (`2754.5 MiB -> 1011.5 MiB`), recovering 100% of significant (`!`) hits with `0.00` bits median score difference.
- On `cmscan` against `metag-example.fa`, all 4 significant hits (including the 5'-truncated `Cobalamin` riboswitch at `934..832 -`) match within `0.30` bits (`med 0.10`) in both `--fmt 1` and `--fmt 2`.
- Gzipped FASTA input (`.fa.gz`) produces byte-identical hit tables to uncompressed FASTA.
