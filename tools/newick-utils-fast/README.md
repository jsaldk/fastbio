# newick-utils-fast

Clean-room Rust multi-call accelerated drop-in replacement for Newick Utilities 1.6 (`nw_*`), built with SIMD scanning (`memchr`), compact flat-arena tree storage, `O(1)` Euler-tour sparse-table LCA, and deterministic Rayon parallelism.

## Features

- **Single multi-call binary** (`2.1 MB` stripped, zero external runtime dependencies beyond `libc`/`libgcc_s`).
- **Identical CLI dispatch** via `argv[0]` basename (stripping `-fast`/`_fast` suffixes) or explicit subcommand (`newick-utils-fast nw_stats ...`), supporting file inputs and `-` (stdin) on single-tree and multi-tree Newick files.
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
- **Deterministic parallelism**: `RAYON_NUM_THREADS=1` and `RAYON_NUM_THREADS=16` produce byte-identical outputs across all multi-tree and pairwise-matrix workloads.
- **Fail-fast safety**: strictly iterative parsing and serialization (no recursion stack overflow on deep trees) with non-zero exit on malformed Newick or missing files.

## Benchmarks

Measured on a 64-core AMD EPYC 7452 Linux workstation (median of 3 runs; Peak RSS via `/usr/bin/time -v`), comparing stock Newick Utilities 1.6 (`C`) vs `newick-utils-fast` at matched `1t` and `16t`. All outputs verified byte-exact (`cmp -s` / MD5).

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

## Parity & Quality Verification

- **60/60** byte-exact (`cmp -s`) parity scenarios across all 12 subcommands (single trees, multi-tree bootstrap files, quoted labels, internal bootstrap support labels, negative/scientific branch lengths, polytomies, unrooted trees, and stdin `-`).
- **12/12** subcommands exit non-zero cleanly (`<2 s`, zero panic) on missing files and malformed/unbalanced Newick inputs.
- **9/9** multi-tree & matrix determinism checks (`RAYON_NUM_THREADS=1 == 16` identical MD5).
- Single-core oversubscription (`taskset -c 0 RAYON_NUM_THREADS=8`) completes cleanly without deadlock or livelock.

## Build & Usage

```bash
cargo build --release
./target/release/newick-utils-fast nw_stats tree.nw
./target/release/newick-utils-fast nw_distance -m m -s l tree.nw
```

Or invoke directly via multi-call symlinks (`nw_stats`, `nw_labels`, `nw_distance`, `nw_reroot`, `nw_prune`, `nw_clade`, `nw_topology`, `nw_order`, `nw_condense`, `nw_rename`, `nw_trim`, `nw_indent`).

## License

BSD-3-Clause. See `LICENSE`.
