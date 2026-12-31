# Fixed target seed shapes

MMseqs uses six layouts for 5, 6 and 7 letters in the target prefilter.
Try specializing the offsets once. Encode the mask check in a signed table
so a single lookup per letter supplies both validity and score. Even six
maximal signed byte scores cannot compensate for one invalid letter.
A threshold of zero or less disables scoring, while masking still applies.

The optional Cargo feature `fixed-seeds` selects the prebuilt C scan.
It leaves the existing sort and first-position deduplication in Rust.
Other layouts fall back to the original extractor. Each worker may now
reserve one output word per input window even for heavily masked records.
The C scan uses a 512-byte local table. No runtime compiler is linked.

## Standalone probe

Run from the tool root on Linux. Use a fresh temporary directory.

```sh
work=$(mktemp -d)
gcc -O3 -fPIC -std=c11 -c csrc/fixed_seeds.c -o "$work/seeds.o"
g++ -O3 -std=c++17 bench/fixed_seeds.cpp "$work/seeds.o" -o "$work/probe"
"$work/probe"
```

For the optional fourth arm, use a trusted local build of
[WarpCC v0.2](https://github.com/CharlesScottBradley/warpcc/tree/8299ef379d17ba6a3bef41f9ee8ab2a1211fc332)
with that revision's header, compiler and static library. Set WARPCC_ROOT
to its absolute path. This trial executes the local source file
`csrc/fixed_seeds.c` as native code. Run only from a reviewed checkout.
The harness supplies the numeric constants. It disables host includes,
ambient symbol lookup and plugins and uses one compiler worker.

```sh
g++ -O3 -std=c++17 -DWITH_WARPCC -I"$WARPCC_ROOT/include" \
    bench/fixed_seeds.cpp "$work/seeds.o" "$WARPCC_ROOT/build/libwarpcc.a" \
    -ldl -pthread -o "$work/probe-jit"
"$work/probe-jit" "$WARPCC_ROOT/build/warpcc"
```

- `offsets_cpp` models runtime offsets with a special case for six letters.
  This is a C++ control. It does not time the existing Rust binary.
- `fixed_c` is the C object called by the Cargo feature.
- `bound_cpp` gives the host compiler the same shape and threshold constants
  as the optional `warpcc` arm. Both compile the same scan.
- `compile_load_ms` is separate from warm execution. Charge context creation
  and compilation before evaluating reuse. A warm win alone cannot justify a JIT.

A reverse-order scalar oracle checks ordered packed words before sorting,
including low 16-bit position wrap, signed scores, ties, short inputs, X,
arbitrary bytes, threshold extremes and buffer guards. Every timed batch is
first checked in full against the oracle. Timings use all rotations of both
forward and reverse order, with a checksum during timing. The 4,096 generated
records have lengths 64–1,024 and a 16-letter masked block in about half.
The probe excludes parsing, sorting, index construction and search.

## Qualify the actual command

Use an offline Cargo cache, a fixed thread count, full-length query and
target files and enough memory for the chosen index. The k=7 offset array
alone exceeds 5 GB. From the same tool directory, set QUERY and TARGET
to local FASTA paths and use a fresh output directory.

```sh
set -eu
work=$(mktemp -d)
cargo test --offline --features fixed-seeds
cargo build --offline --release --target-dir "$work/base"
cargo build --offline --release --features fixed-seeds --target-dir "$work/trial"
for k in 5 6 7; do
  for spaced in 0 1; do
    for mode in base trial; do
      out="$work/$mode-$k-$spaced"
      "$work/$mode/release/mmseqs-fast" easy-search "$QUERY" "$TARGET" \
        "$out.m8" "$out.tmp" --device cpu --threads 1 -k "$k" \
        --prefilter-mode 0 --spaced-kmer-mode "$spaced"
    done
    cmp "$work/base-$k-$spaced.m8" "$work/trial-$k-$spaced.m8"
  done
done
```

Check against pinned upstream output separately. Repeat with representative
masking, sensitivity, exact matching and thread counts. Alternate launch
order, keep output comparison outside timing and report end-to-end wall
time, peak RSS and any outliers before considering a default change.

## Local kernel results

[Five runs](fixed_seeds_x64.csv) on one pinned virtual CPU, AMD EPYC 9V74,
Linux x86-64, GCC/G++ 14.2 at `-O3`. The library used the same optimization
level. A GCC stage-zero bootstrap needed two pointer assignments changed
from `false` to `nullptr` in a temporary parser copy. This bootstrap then
built the unmodified pinned WarpCC source at `-O3`, without the optional
runtime training cache. The optimized compiler produced the measured JIT code.

Each row records one process's medians over eight balanced timed passes
for one shape, plus a single compile and load. Context creation is shared
by all six rows in a process. All packed outputs matched the independent
oracle. Native arms also passed ASan and UBSan with leak detection disabled.

The median control time divided by the median fixed C time ranged from
1.28× to 2.29× across the six shapes. For the spaced 6-mer,
the C++ offset control took 13.675 ms, fixed C 9.296 ms, constant-bound
C++ 10.981 ms and warm WarpCC 9.423 ms per 2,223,240 residues. The JIT
beat both prebuilt arms in only two of five runs for this shape. For the
spaced 5-mer it won five of five, at 8.136 ms versus 9.755 ms for the
faster prebuilt median. Its 11.210 ms median compile and load plus
0.432 ms context creation would take about eight such batches to amortize
assuming identical throughput and reuse. Timings fluctuate on this host.
These measurements establish neither Rust parity nor a whole-search gain.
