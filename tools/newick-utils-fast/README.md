# newick-utils-fast

Clean-room Rust multi-call accelerated drop-in replacement for Newick Utilities 1.6 (`nw_*`), built with SIMD scanning (`memchr`), compact flat-arena tree storage, `O(1)` Euler-tour sparse-table LCA, fast exact 6-significant-digit `%g` formatting, hoisted per-worker scratch buffers, and deterministic chunked Rayon parallelism.

## Features

- **Single multi-call binary** (`2.1 MB` stripped, zero external runtime dependencies beyond `libc`/`libgcc_s`/`libm`).
- **Identical CLI dispatch** via `argv[0]` basename (stripping `-fast`/`_fast` suffixes) or explicit subcommand (`newick-utils-fast nw_stats ...`), supporting file inputs and `-` (stdin) on single-tree and multi-tree Newick files.
- **Pure CPU default**: zero GPU/CUDA dependencies (`0` VRAM, zero `libcuda` loads).
- **12 supported tools**:
  - `nw_stats`: tree summary statistics (`-f l|c`, `-H`)
  - `nw_labels`: label extraction (`-I`, `-L`, `-r`, `-t`)
  - `nw_distance`: root, parent, LCA, and pairwise matrix distances (`-m r|l|p|m`, `-s a|l|i|f`, `-n`, `-t`, target selection)
  - `nw_reroot`: outgroup LCA rerooting, longest-branch rerooting, lax mode (`-l`), and derooting (`-d`)
  - `nw_prune`: node/clade pruning with unary collapse (`-v`, `-f <labels_file>`)
  - `nw_clade`: clade and sibling extraction (`-c <n>`, `-m`, `-r`, `-s`)
  - `nw_topology`: strip branch lengths and/or labels (`-b`, `-I`, `-L`)
  - `nw_order`: canonical child ordering (`-c a|n|d`, `-r`)
  - `nw_condense`: collapse pure clades sharing identical leaf labels
  - `nw_rename`: batch map-file or single-pair label renaming (`-l`)
  - `nw_trim`: depth-based or ancestor-count tree trimming (`-a`)
  - `nw_indent`: lexical Newick indentation and compaction (`-c`, `-t <text>`)
- **Deterministic parallelism**: `RAYON_NUM_THREADS=1`, `8`, and `16` produce byte-identical outputs across all multi-tree and pairwise-matrix workloads.
- **Fail-fast safety**: strictly iterative parsing and serialization (no recursion stack overflow on deep trees) with non-zero exit on malformed Newick or missing files.

## What's New in v0.2.0

- **Fast exact `%g` formatter**: direct 6-significant-digit integer path for values in `[1e-4, 1e6)` with wide halfway-tie guard falling back to `ryu`/exact formatting.
- **Chunked zero-copy distance matrix**: flattened `sel_occ`/`sel_dist`/`sel_labels` arrays, row-chunked Rayon output with no per-row allocation and no redundant full-matrix concatenation copy.
- **Hoisted per-worker scratch buffers**: `TreeScratch` reuses arena `nodes`, `extra`, traversal stacks, and temporary buffers across trees in chunked multi-tree runs.
- **Precomputed option lookup tables**: `nw_reroot`, `nw_prune`, and `nw_clade` build `FxHashSet`/`FxHashMap` tables once instead of per tree.
- **Parser & scanner fast paths**: removed the redundant pre-parse comma-counting pass, added single-branch ASCII fast-skip for whitespace/comments, fixed `memchr2` comment scanning, and added contiguous-run copying in `nw_indent -c`.

## Benchmarks

### v0.1.0 -> v0.2.0 Upgrade (AMD EPYC 7452, median of 3 runs)

All 18 workloads verified byte-exact (`SHA256`) against `v0.1.0` and deterministic across `1t`, `8t`, and `16t`. Peak RSS measured via `/usr/bin/time -v` at `16t`.

```text
Workload                      v0.1 1t  v0.2 1t   1t x  v0.1 16  v0.2 16  16t x      RSS16 (MB)  Parity
------------------------------------------------------------------------------------------------------
100k: nw_stats                 0.0152   0.0119  1.27x   0.0143   0.0114  1.26x    3.0 ->   4.0   EXACT
100k: nw_labels -I             0.0168   0.0129  1.30x   0.0182   0.0128  1.42x    5.0 ->   6.0   EXACT
100k: nw_distance -mrn         0.0435   0.0336  1.29x   0.0446   0.0333  1.34x   17.0 ->  18.0   EXACT
100k: nw_reroot                0.0357   0.0344  1.04x   0.0358   0.0302  1.18x   14.0 ->  16.0   EXACT
100k: nw_prune (10)            0.0351   0.0288  1.22x   0.0348   0.0314  1.11x   14.0 ->  15.0   EXACT
100k: nw_topology              0.0192   0.0127  1.52x   0.0185   0.0126  1.48x    4.0 ->   5.0   EXACT
100k: nw_order                 0.0356   0.0311  1.14x   0.0370   0.0301  1.23x   14.0 ->  16.0   EXACT
100k: nw_indent -c             0.0160   0.0147  1.08x   0.0147   0.0142  1.03x    6.0 ->   7.0   EXACT
500: nw_distance -mm           0.1371   0.0641  2.14x   0.0284   0.0217  1.31x    8.0 ->   3.0   EXACT
1k: nw_distance -mm            0.5442   0.2450  2.22x   0.0918   0.0571  1.61x   62.0 ->  24.0   EXACT
2k: nw_distance -mm            2.2743   0.9530  2.39x   0.4105   0.2568  1.60x  232.8 -> 112.0   EXACT
1000x2k: nw_stats -fl          0.2201   0.1363  1.61x   0.0659   0.0631  1.05x   50.0 ->  50.0   EXACT
1000x2k: nw_labels -I          0.2496   0.1688  1.48x   0.0819   0.0760  1.08x   54.0 ->  51.0   EXACT
1000x2k: nw_topology           0.3152   0.1828  1.72x   0.0941   0.0875  1.08x   66.0 ->  67.0   EXACT
1000x2k: nw_reroot             0.5213   0.3839  1.36x   0.1543   0.1376  1.12x   95.0 -> 102.0   EXACT
1000x2k: nw_prune (5)          0.4971   0.3696  1.34x   0.1558   0.1276  1.22x   96.0 -> 100.0   EXACT
1000x2k: nw_order              0.5397   0.3722  1.45x   0.1506   0.1490  1.01x   95.0 ->  99.0   EXACT
1000x2k: nw_distance -mrn      0.7147   0.3729  1.92x   0.1459   0.1105  1.32x   78.0 ->  75.0   EXACT
```

### Stock Newick Utilities 1.6 -> Fast v0.1.0 Reference (64-core AMD EPYC 7452)

```text
Workload                     Stock (s)   Fast 1t (s)   Fast 16t (s)   Speedup 1t   Speedup 16t   RSS (Stock -> Fast)   Parity
------------------------------------------------------------------------------------------------------------------------------
100k leaves: nw_stats           0.1353        0.0184         0.0178         7.4x          7.6x    39.0 MB ->  4.0 MB    EXACT
100k leaves: nw_labels -I       0.1301        0.0212         0.0195         6.1x          6.7x    39.0 MB ->  6.0 MB    EXACT
100k leaves: nw_distance -mrn   0.2239        0.0569         0.0567         3.9x          3.9x    51.0 MB -> 18.0 MB    EXACT
100k leaves: nw_reroot          0.4759        0.0428         0.0437        11.1x         10.9x    93.5 MB -> 15.0 MB    EXACT
100k leaves: nw_prune (10)      0.3425        0.0412         0.0393         8.3x          8.7x    93.5 MB -> 16.0 MB    EXACT
100k leaves: nw_order           0.2932        0.0428         0.0437         6.8x          6.7x   100.0 MB -> 16.0 MB    EXACT
100k leaves: nw_topology        0.2167        0.0223         0.0216         9.7x         10.1x    69.0 MB ->  6.0 MB    EXACT
500 leaves: nw_distance -mm     9.9430        0.0473         0.0140       210.2x        710.6x     3.0 MB ->  4.0 MB    EXACT
1k leaves: nw_distance -mm     75.0845        0.1845         0.0348       406.9x      2,156.2x     5.0 MB ->  9.0 MB    EXACT
2k leaves: nw_distance -mm     >600s*         0.7395         0.1274       >800x*      >4,700x*        n/a -> 59.0 MB  1t==16t
1000x2k trees: nw_stats -fl     1.6892        0.2400         0.0760         7.0x         22.2x     1.0 MB -> 55.0 MB    EXACT
1000x2k trees: nw_reroot        5.1867        0.5759         0.1951         9.0x         26.6x     2.0 MB ->108.0 MB    EXACT
1000x2k trees: nw_topology      3.0421        0.3241         0.1097         9.4x         27.7x     2.0 MB -> 79.0 MB    EXACT
1000x2k trees: nw_order         4.5791        0.6214         0.1961         7.4x         23.3x     3.0 MB ->109.0 MB    EXACT
1000x2k trees: nw_prune (5)     4.5889        0.6328         0.2122         7.3x         21.6x     2.0 MB ->107.0 MB    EXACT
```

\* Stock `nw_distance -m m -s l` exhibits cubic `O(N^3)` scaling (`9.94 s` at `N=500`, `75.08 s` at `N=1,000`, `>600 s` at `N=2,000`); `newick-utils-fast` computes pairwise distances with an `O(N log N)` Euler-tour sparse table and `O(1)` LCA queries parallelized over rows with Rayon.

## Build & Usage

```bash
cargo build --release
./target/release/newick-utils-fast nw_stats tree.nw
./target/release/newick-utils-fast nw_distance -m m -s l tree.nw
```

Or invoke directly via multi-call symlinks (`nw_stats`, `nw_labels`, `nw_distance`, `nw_reroot`, `nw_prune`, `nw_clade`, `nw_topology`, `nw_order`, `nw_condense`, `nw_rename`, `nw_trim`, `nw_indent`).

## License

BSD-3-Clause. See `LICENSE`.
