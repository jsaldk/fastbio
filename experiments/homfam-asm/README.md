# Exact nearest-neighbour scans in Linux x86-64 assembly

An isolated CPU experiment for the search order of `find_nearest` in
[FastBio's MAFFT tree builder](../../tools/mafft-fast/crates/mafft-tree/src/musclesupg.rs).
It tests the candidate list idea from
[fast-mafft](https://github.com/yih0nk/fast-mafft/blob/main/CHANGES.md).
All four binaries use only GNU as, ld, SSE2 and Linux syscalls. Python
generates fixtures, runs a separate oracle and records measurements.

```sh
make audit
make check
taskset -c 2 make bench  # select an allowed logical CPU
python3 verify.py ./full ./nearest /path/to/another/implementation
```

The two scan binaries share a source. `full` performs a fresh scan.
`nearest` uses that strategy for one mask. For multiple masks it builds a
stable list of up to 16 closest neighbours per row during the first scan,
including inactive neighbours. A list costs 256 bytes per row. Every omitted
neighbour is at least as late in the stable ordering as every retained one.
Thus the first active candidate wins. If all 16 are inactive the routine
rescans the entire row. At equal distance, the forward interval wins over
the lower interval, then the smaller index wins. No floating-point sums
are reordered.

**Scan kernel scope.** The triangle is immutable within one invocation. Changing
distances during a tree merge requires maintaining or invalidating the
cache. Reusing these lists blindly across such updates would be incorrect.
This measures one scan kernel on synthetic data. Full guide trees, HomFam
alignments and default tool behaviour remain separate.

## Binary protocol for the scan binaries

All fields are little-endian. Stdin starts with two unsigned 64-bit counts,
`n` in 1..100000 and `rounds` in 1..1000000. The next n(n−1)/2 binary64
entries are the strict upper triangle in row order, starting at (0,1).
Each round supplies n bytes of 0 or 1. One indicates active. Stdout has n
records per round, each a zero-based u64 neighbour followed by its binary64
distance. For active i, visit active j strictly above i in ascending order,
then active j below i in ascending order, accepting only a strict improvement
over the current minimum. Inactive rows and rows without an improvement
emit (0, f64::MAX). The executable exits 2 on invalid counts, illegal masks
or short input. Consume output only on success. Input beyond the specified
rounds is rejected.

## Measurement

`make bench` first runs byte comparisons against the Python oracle. It then
compares complete SHA-256 digests with `full` for each timed case. The timing
includes the small `measure` launcher, process creation and file I/O. The
launcher forks after Python has been replaced, so Linux wait4 measures the
child's peak RSS without counting fixture generator memory. Each variant
gets a warm-up then seven runs in alternating order. The report gives median
elapsed milliseconds and maximum peak RSS in KiB. Dense fixtures use 95%
to about 46% active rows. Sparse fixtures use 5%. An initial cache build
can cost more than it saves on sparse masks.

## Mixed-linkage guide tree

`make tree` builds a separate dynamic guide-tree executable. Feed it a
little-endian u64 leaf count (2 through 100000) and one strict upper
triangle of binary64 distances in row order, then EOF. Distances must
be finite and within [0, 10]. Malformed input exits 2 before any output.
Each of the n−1 little-endian `<QQdd` output records gives the retained
and retired representative indices (smaller first) and their respective
branch lengths. Replaying these merges on singleton leaves recovers the
ordered guide tree.

`tree.s` uses one mutable triangle and O(n) auxiliary space. A single
sequential pass builds both forward and lower minima, preferring forward
on ties. After each merge only one distance changes for each other
surviving row. Removing the retired representative before the update
allows immediate exact repair of stale entries. The changing matrix uses
one cached neighbour per row, independent of the static top-16 experiment.
This code targets FastBio's default MAFFT mix (0.1) with separate SSE2
multiplications and addition. Worst-case repeated rescans remain cubic.

`make check` compares the complete merge stream against a two-phase Python
oracle including ties and signed zeros. `python3 verify_tree.py ./tree`
runs this part alone. Distance computation from FASTA and progressive
alignment are outside this executable.

## Replaying a HomFam distance matrix

[The CI recipe](../../.github/workflows/homfam-tree.yml) copies the reference
adapter into the mafft-tree examples and builds it against the current Rust
implementation. It freezes the first-pass protein six-mer distances once,
outside the measured region. The same bytes reach every program by stdin.
One ordered output record captures both surviving and removed representative
IDs and the exact binary64 branch lengths. A single disagreement fails the
run. The baseline uses the existing borrowing API and stores membership
vectors. Both costs are part of its reported RSS. Compare a consuming Rust
build separately when testing the ownership change in #98. All paths include
process launch and binary I/O. None of these tree timings includes alignment.

## Standalone pure x86-64 ASM MAFFT FFT-NS-2 and Top-16 UPGMA

Extending the PR #101 scan (`nearest.s`) and guide-tree (`tree.s`) binaries, this directory now also builds three additional **zero-libc, zero-C, zero-Rust, zero-FMA** static x86-64 executables assembled solely with `as --64` and `ld -static -z noexecstack`:

- `tree_top16` (`tables.s`, `sys.s`, `upgma.s`, `tree_top16_main.s`): drop-in compatible with `tree`'s stdin/stdout protocol (`--thread N` optional), adding two-sweep cache-friendly initialization, dynamic top-16 lexicographic candidate certificates, guarded software prefetch, and adaptive `clone`+`futex` multithreading. Verified byte-exact against `verify_tree.py` (240 trees, 6,320 merges, 10 invalid inputs rejected) and `tree` on `n=4000` ties.
- `mafft_asm` (`tables.s`, `sys.s`, `fasta.s`, `kmer.s`, `upgma.s`, `dp.s`, `fft.s`, `msadist.s`, `prog.s`, `main.s` with `--defsym PGO_LAYOUT=1` and `hot.ld`): complete standalone MAFFT FFT-NS-2 aligner (`--thread N --retree R --maxiterate 0 [--quiet] [--amino|--nuc] [--profile] <input.fa>`), using static `.text.hot`/`.text.cold` section split and `.p2align 6` hot-loop alignment (zero runtime/dataset calibration).
- `mafft_asm_compact`: identical source built without `PGO_LAYOUT=1` or `hot.ld` for direct code-layout A/B benchmarking.

### Architecture highlights

- **Runtime & memory (`sys.s`, `main.s`):** `_start` with CPUID check (`AVX2 + POPCNT + OSXSAVE`), direct Linux x86-64 syscalls (`openat`, `fstat`, `mmap`, `madvise(MADV_HUGEPAGE)`, `munmap`, `mremap`, `read`, `write`, `clone`, `futex`, `clock_gettime`, `exit_group`), persistent `clone`+`futex` worker pool, and strict lifecycle `munmap` (Pass-1 distance matrix freed before Pass-1 progressive; Pass-1 MSA freed before Pass-2 UPGMA).
- **Exact tables (`tables.s`, generated by `gen_tables.py`):** Precomputed BLOSUM62, Kimura-2P PAM200 DNA + IUPAC ambiguity, Miyata polarity/volume, `blosum62_vshuf_tbl` for 32-row AVX2 `vpshufb`, and `sin(pi / 2^k)` hex quads. **Zero FMA instructions** anywhere in the binary (`make audit` fails if any `vfmadd`/`vfmsub`/`vfnmadd`/`vfnmsub` appears in `objdump -d`).
- **Stage 1 (`kmer.s`):** Protein 6-group & DNA 4-group exact 6-mer distances with element decomposition (`<=512`-bit `POPCNT` bitmasks + exact `occ>=5` overflow + precomputed-span CSR + precomputed unfused `lenfac` + 4-wide AVX2 conversion).
- **Stages 2 & 5 (`upgma.s`):** Dynamic top-16 mixed-linkage UPGMA v2 (`sueff=0.1`) with lock-free single-word persistent-pool phase barrier (zero `futex` syscalls inside the merge loop, `sched_yield` backoff for oversubscription safety), equal-area L1-tiled AVX2 4-wide two-sweep initialization, split SoA top-16 certificates (8-byte hot `thv[N]` with tighten-bound on full-alive overflow), 3-region branchless parallel update (`i<im` / `im<i<jm` / AVX2 4-wide `i>jm`) that builds `im`'s new top-16 certificate and folds next-`im` selection (eliminating serial O(N) scan), parallel column-chunked rescan with software prefetch for shortlist misses, exact `rank_i(j)` tie-breaking, O(N) binary guide tree, and O(N·depth) `counteff_simple_double` sequence weights.
- **Stages 3 & 6 (`dp.s`, `fft.s`, `prog.s`):**
  - 4-column AVX2 SOA `match_calc` (`dp_build_sparse4`), 4-wide AVX2 Hillis–Steele prefix-scan Gotoh DP (`A__align` & `G__align11`) with exact `>` vs `>=` ties and scalar tail cleanup.
  - Exact `Falign` (`seq_vec_5`/`seq_vec_3`, radix-2 Cooley–Tukey FFT, single-pass descending-hat `alignableReagion`, O(ncut²) `blockAlign2`, zero-copy sub-profile segment DP).
  - Critical-path max-heap DAG scheduler, tree-stored 1-byte op streams in per-thread bump arenas, 15-slot per-thread cached profile pool, O(log N) heavy-light iterative subtree materializer, and parallel O(N·W) final MSA materializer.
- **Stage 4 (`msadist.s`):** Exact `naivepairscorefast` with L1-tiled (`JBLK=4096`) 32-row AVX2 `vpshufb` dense BLOSUM62 accumulation, precomputed-span sparse/DNA CSR, branchless 4-row AVX2 carry-propagation + nibble-LUT popcount gap runs, and `vmovntpd` streaming stores (`N >= 4096`).

### Build, audit, and scope

```sh
make all      # builds nearest, full, measure, tree, tree_top16, mafft_asm, mafft_asm_compact
make audit    # verifies static ELF, zero INTERP/DYNAMIC, empty nm -u, zero FMA instructions
make check    # runs audit + verify.py + verify_tree.py
./mafft_asm --thread 16 --retree 2 --maxiterate 0 input.fa > aligned.fa
```

**Scope boundaries (explicitly disclosed):**
- **Verified 100% byte-identical** to stock MAFFT `7.526` across all 9 HomFam benchmark inputs (`prot2k`, `homfam_sdr_sub3k`, `homfam_rvp_sub5k`, `homfam_p450_n20000`, `homfam_p450_n20001`, `homfam_p450`, `homfam_Acetyltransf`, `homfam_sdr`, and 93,681-sequence `homfam_rvp`), plus unseen `homfam_aldosered` (13,277 protein seqs), `rnasim1k` (RNA), `sim1k` (DNA), and small protein/DNA fixtures.
- **Not implemented:** MAFFT's `alg = 'M'` (`>30,000`-column `MSalignmm` / `Falign_udpari_long` memsave switch — e.g. `edge.fa` completes at the identical `59,129` aligned width in `44.5s` but diverges where `MSalignmm` differs from `A__align`), `--maxiterate > 0` iterative refinement, `--parttree`/`--memsavetree`, and standalone pure-ASM `FAMSA`/`FastTree` executables.
