# hhsuite-fast

> **Original tool:** [HH-suite 3.3.0](https://github.com/soedinglab/hh-suite) (`hhsearch`, `hhblits`)
> **Original authors:** Martin Steinegger, Markus Meier, Milot Mirdita, Harald Vöhringer, Stephan J. Haunsberger, Johannes Söding
> **Paper:** Steinegger M. *et al.* "HH-suite3 for fast remote homology detection and deep protein annotation." *BMC Bioinformatics* 20, 473 (2019). [doi:10.1186/s12859-019-3019-7](https://doi.org/10.1186/s12859-019-3019-7)
> **Upstream license:** GPL-3.0 (this port is GPL-3.0-or-later too)
>
> This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

`hhsuite-fast` v0.3.0 is a single native binary that re-implements HH-suite 3.3.0 `hhsearch` and
`hhblits`. It takes the same command line, reads the same databases (`.hhm`, `.a3m`,
ffindex `_a3m`/`_hhm`/`_cs219`), and writes the same `.hhr` and `-oa3m` files. On the
same machine, the output is **byte-identical** to upstream: hit ranking, scores, E-values,
P-values, Prob%, alignments and the merged A3M.

It is written in Rust with AVX-512/AVX2 kernels chosen at run time (with scalar fallback),
column-batched L1/L2 cache-tiled CRF pseudocounts with zero-count skipping, SIMD Viterbi
for both pass 1 and alternative (`cell_off`) passes, parallelized prefilter query-profile
construction with SIMD horizontal max and hoisted validation, parallel MAC realignment
across `-cpu` workers (preserving exact per-group order and `pb` state), and chunked CPU
pass-1 processing to bound peak memory on large databases. The first Viterbi pass can
also run on an NVIDIA GPU through a CUDA backend that is loaded at run time (CUDA 13 or 12).
Without a GPU, or with `CUDA_VISIBLE_DEVICES=""`, it uses the CPU kernels and gives the same output.

## Speed

Same inputs, same machine, upstream and `hhsuite-fast` run one after the other. There are 37 searches:
8 queries × {`hhsearch`, `hhblits -n 2` on a DB without `_hhm`, `hhblits -n 3` with `_hhm`}
against a 6000-profile ffindex DB, plus 13 mixed searches against a 400-profile DB. Both DBs
are every k-th entry of the public ColabFold `pdb100` A3M database (MSAs capped at 1000 and
2000 sequences), with `_hhm` and `_cs219` built by upstream `hhmake`/`cstranslate`
(`scripts/make_test_db.py`).
Every output was compared byte for byte with upstream (the `.hhr` without the Date/Command
lines, and the `-oa3m` file).

### v0.3.0 CPU-only delta (AMD EPYC 7452, AVX2, 2000-entry DB, 428 aa query)

Median of 3 runs per configuration against upstream HH-suite 3.3.0 (reference `-cpu 1` for
exact parity; upstream itself can vary in rare tie orders at `-cpu 16`). Peak RAM is reported
in MB.

| Workload | Threads | Upstream | v0.2.0 | v0.3.0 | vs v0.2.0 | vs Upstream | Peak RAM (Upstream → v0.3.0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hhsearch` | 1 | 3.560 s | 1.828 s | 1.370 s | **1.33x** | **2.60x** | 180.3 → 113.2 MB |
| `hhsearch` | 8 | 1.613 s | 0.425 s | 0.356 s | **1.19x** | **4.53x** | 713.1 → 131.4 MB |
| `hhsearch` | 16 | 2.313 s | 0.383 s | 0.297 s | **1.29x** | **7.79x** | 1318.4 → 139.3 MB |
| `hhblits -n 2` | 1 | 4.913 s | 1.996 s | 1.273 s | **1.57x** | **3.86x** | 161.5 → 46.0 MB |
| `hhblits -n 2` | 8 | 2.793 s | 0.538 s | 0.395 s | **1.36x** | **7.07x** | 850.5 → 54.4 MB |
| `hhblits -n 2` | 16 | 4.361 s | 0.445 s | 0.406 s | **1.10x** | **10.75x** | 1674.5 → 52.2 MB |

Parity: byte-identical `.hhr` (excluding Date/Command) and `-oa3m` against upstream `-cpu 1`
and `v0.2.0`, with exact `1t == 8t == 16t` determinism.

### GPU node (NVIDIA RTX A5000 + 8 cores of an Intel Xeon E5-2680 v4), `-cpu 8` (v0.2.0 receipt)

| Workload | Upstream | hhsuite-fast `--device cuda` | hhsuite-fast `--device auto` (default) | Peak RAM / VRAM |
|---|---|---|---|---|
| `hhsearch`, 8 queries × 6000 templates | 26.9 s (0.30 queries/s) | 11.3 s, **2.39x** (0.71 queries/s) | 11.2 s, **2.40x** | 1110 → 869 MB RAM, 0 → 209–654 MB VRAM |
| `hhblits -n 2`, a3m-only DB | 46.9 s | 23.7 s, **1.98x** | 22.5 s, **2.09x** | 1273 → 438 MB |
| `hhblits -n 3`, DB with `_hhm` | 33.4 s | 12.5 s, **2.68x** | 10.1 s, **3.31x** | 1127 → 264 MB |
| 13 mixed searches, 400 templates | 32.3 s | 15.5 s, **2.09x** | 12.4 s, **2.61x** | 1027 → 368 MB |
| **All 37 searches** | **139.4 s** | **62.9 s, 2.22x** | **56.1 s, 2.48x** | |

### CPU only (AMD EPYC 7702, no GPU)

| Workload | `-cpu 8`: upstream → hhsuite-fast | `-cpu 1`: upstream → hhsuite-fast | Peak RAM (`-cpu 8`) |
|---|---|---|---|
| `hhsearch`, 8 queries × 6000 templates | 19.2 s → 10.1 s, **1.91x** | 52.4 s → 33.8 s, **1.55x** | 1094 → 886 MB |
| `hhblits -n 2`, a3m-only DB | 38.8 s → 17.6 s, **2.21x** | 63.1 s → 44.7 s, **1.41x** | 1186 → 201 MB |
| `hhblits -n 3`, DB with `_hhm` | 27.8 s → 8.3 s, **3.34x** | 36.4 s → 15.7 s, **2.32x** | 1049 → 99 MB |
| 13 mixed searches, 400 templates | 25.4 s → 9.2 s, **2.77x** | 42.7 s → 32.5 s, **1.32x** | 981 → 263 MB |
| **All 37 searches** | **111.2 s → 45.1 s, 2.46x** (best case 7.7x) | **194.7 s → 126.7 s, 1.54x** (best case 2.9x) | |

Parity: all 37 outputs are byte-identical to upstream on every device and thread count.
Upstream itself is not deterministic at `-cpu > 1` in rare tie orders. In those cases (1–3
per run) the reference is upstream at `-cpu 1`, which `hhsuite-fast` matches at any `-cpu`.

**How I read this:** the speed-up is real but modest, about 2–2.5x. It is nowhere near 20–100x. With exact
output parity, the heavy steps must keep upstream's floating-point operation order. Those steps are the
Viterbi/MAC dynamic programming, sequence-weight filtering, and HMM construction from each
template A3M, and upstream already runs them as AVX2 code. The GPU only speeds up the first
Viterbi pass, which is about 0.5 s of a 1.5 s search. Template parsing, filtering and the
posterior realignments stay on the CPU. `--device auto` therefore uses the GPU only when the pass-1
workload is large enough to repay CUDA start-up.

### Notes on exactness

- Results do not depend on thread count, SIMD width (AVX-512 vs AVX2), GPU vs CPU, or the
  CUDA 13 vs CUDA 12 backend.
- Upstream's AVX2 build uses the approximate-reciprocal instruction (`rcpps`) when building
  profiles, and its last bits differ between Intel and AMD CPUs. Upstream output therefore
  differs slightly (for example, a Prob% digit) between vendors. `hhsuite-fast` reproduces
  this, so compare against upstream run on the same machine.
- The reference is the official 3.3.0 AVX2 release binary. Its `fast_log2` lookup table is built
  with double-precision `log`. If you compile upstream from source with a current GCC, one call
  site uses single-precision `logf` instead. That table differs, and the header `Neff` of some
  queries can then differ from the release in the 6th digit. `hhsuite-fast` follows the release.
- Unknown options are ignored with a warning, as upstream does (`WARNING: Ignoring unknown
  option ...`); a value that follows an unknown flag is skipped the same way.
- Not supported (exits with an error): `-glob` global alignment, `-opsi`, `-atab`, `-Ofas/-Oa2m/-Oa3m`,
  and HMMER-format templates.

## Drop-in usage

```sh
# exactly like upstream (argv[0] picks the mode)
bin/hhsearch -i query.a3m -d /path/to/db -o out.hhr -oa3m out.a3m -cpu 8
bin/hhblits  -i query.a3m -d /path/to/uniclust -n 3 -o out.hhr -oa3m out.a3m -cpu 8 -e 1e-3

# or as subcommands, with an explicit engine
bin/hhsuite-fast hhsearch -i query.hhm -d db -o out.hhr --device cuda
bin/hhsuite-fast hhblits  -i query.a3m -d db -o out.hhr --device cpu

bin/hhsuite-fast --version       # print version
bin/hhsuite-fast --info          # CPU SIMD level, CUDA backend found
```

- `--device auto` (default): uses the GPU for large first-pass blocks, otherwise the CPU.
  `--device cuda` requires a GPU and exits with an error if none is usable. `--device cpu`
  never touches CUDA.
- `wrappers/hhsearch` and `wrappers/hhblits` are portable shell wrappers for putting on `PATH`.
- Environment: `HHSUITE_FAST_LIB_DIR` (directory of the CUDA backends; default `../lib`
  next to the binary), `HHSUITE_FAST_CUDA=cu12|cu13` (force one backend),
  `HHSUITE_FAST_TIMING=1` (per-stage timings on stderr).

## Requirements & build

- Runtime: Linux x86-64 with AVX2 (AVX-512 is used when present). The binary links only
  `libc`, `libm` and `libgcc_s`. GPU: NVIDIA driver for CUDA 12 or 13; Turing (sm_75) to
  Blackwell (sm_120) are supported, with PTX for newer GPUs.
- Build the CLI: `cargo build --release` (Rust stable, no crates).
- Build the CUDA backends: `scripts/build_cuda.sh <out_dir>`. It needs CUDA 13 and CUDA 12 toolkits
  and produces `libhhsuite_fast_cuda.so` (sm_75–sm_120 + compute_120 PTX) and
  `libhhsuite_fast_cuda_cu12.so` (sm_75–sm_90 + compute_90 PTX). Both are static-cudart,
  stripped, without `-lineinfo`.
- Tests: `cargo test --release`. The parity tests compare against dumps from an instrumented
  upstream build (`HHSF_HARNESS`, `HHSF_DATA`) and are skipped when those are absent.
- Test databases: `scripts/make_test_db.py` samples a public A3M ffindex and builds
  `_a3m`/`_hhm`/`_cs219` databases with the upstream tools.

## License

GPL-3.0-or-later, see `LICENSE`. HH-suite is © its authors and distributed under GPL-3.0.
