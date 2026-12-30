# Experimental FoldMason CPU parity · 30 December 2026

This branch builds on [PR 128](https://github.com/jsaldk/fastbio/pull/128) at
`e45f10c372a74c4065775477d6763f7c1b062914`. Both features are opt-in.
Keep the existing defaults. Agreement on guide trees does not establish
alignment parity, and mean reference accuracy declined relative to PR 128.

## Where the results diverge

1. On five stock regression domains, the first different Cα payload byte
   was offset 14 of d1b0ba_, residue 7 x. Stock truncates the scaled double
   to −4022. Rust rounded after conversion to f32, yielding −4023.
   `experimental-stock-ca` prequantizes mode-2 createdb after 3Di encoding.
   The unrefined Rust path skips Cα, so this cannot explain the shared-DB gap.
2. On the same stock DB, A–A scores were 4/21 in Rust and 7/11 in stock
   for AA/3Di. The first SW score was 37 versus 1592. The experimental guide
   recovers matrix scaling, marginal reconstruction, bias and per-channel
   rounding. Stock uses the AA matrix for both local guide corrections.
   The [3Di matrix](https://github.com/steineggerlab/foldmason/blob/dd3c235/lib/foldseek/data/mat3di.out)
   is copied from upstream under GPLv3. The trace fixture is test-only.
3. `experimental-stock-guide` uses raw SW scores and a maximum spanning tree
   in place of self-normalized UPGMA. Prim uses the stock tie order with one
   i32 triangle and O(n) auxiliary memory. Only the selected edges are sorted.
   The output permutation places profiles ahead of singletons after refinement.
   Profile/profile ordering by 3Di Neff remains unresolved.
4. Forcing PR 128 to read the stock guide reproduces the experimental aligned
   rows by ID on the five primary panels. In the first d1naza_/d1urva_ merge,
   column 81 differs. Stock picked TM-align (internal pair LDDT 0.757013
   versus 0.752396 for 3Di). Stock emits KKK--GH-HE, stock with TM selection
   disabled emits KKKGHH---E, and Rust emits KKKGHHE---. The neighborhood
   score map and TM candidate selection are absent in the Rust progressive path.

## Local measurements

One serial CPU pass over 348 sequence-checked [HOMSTRAD families](https://github.com/minmarg/gtalign-evaluation/blob/a996e7dfbd520b95f6a18438f86f7d22c871a95a/homstrad.tar.bz2)
with 1,780 chain entries. Sum of process wall times for structuremsa on shared
stock databases, one thread, no refinement. Peak is the largest child RSS.
Mean pair F1 uses curated aligned residue pairs with equal family weight.

| Build | Seconds | Peak KiB | Mean F1 | Exact tree + AA + 3Di |
|---|---:|---:|---:|---:|
| [Stock AVX2](https://github.com/steineggerlab/foldmason/releases/tag/4-dd3c235) | 52.111 | 84,760 | 0.88108 | 348/348 |
| PR 128 | 4.027 | 3,676 | 0.88266 | 0/348 |
| Both features | 3.331 | 4,120 | 0.87951 | 17/348 |

The experiment matched 348/348 raw stock trees. Removing only trailing
whitespace gave 147/348 matches for PR 128. Both raw FASTAs matched on
13 families before and 17 after. Normalizing row order gave 19 in each.
The experimental mean F1 fell by 0.315 percentage points versus PR 128
(52 wins, 206 ties, 90 losses). Some families share structures.

The 2,400-chain synthetic stress test used two threads, one warm-up and
five timed repeats. Median seconds and maximum KiB were 0.45282 / 103828
on main 262b2dc, 0.33231 / 25516 on PR 128, 0.36093 / 25828 with features
off and 0.28693 / 15076 with both on. This preserves the 75% memory saving
with features off and gives 85.48% with both on. Only the feature-off path
retains the original Rust output. A clean replay reproduced all 414 timed
and warm-up output triples across the stress test and 17 real configurations.

## Offline regression commands

Run from tools/foldmason-fast with an unmodified dd3c235 binary and checkout.
Use Python 3 with assertions enabled. Keep the two target directories separate.

```bash
export STOCK=/local/bin/foldmason CPP=/local/foldmason
export CUDA_VISIBLE_DEVICES=
cargo test --locked --offline --release --lib
cargo build --locked --offline --release --bins --examples
export CARGO_TARGET_DIR="$PWD/target/stock-experiment"
features=experimental-stock-guide,experimental-stock-ca
cargo test --locked --offline --release --lib --features "$features"
cargo build --locked --offline --release --bins --examples --features "$features"
candidate="$CARGO_TARGET_DIR/release/foldmason-fast"
python3 tools/stock_regression.py "$STOCK" "$candidate" "$CPP"
python3 tools/stock_order.py "$STOCK" "$candidate" "$CPP"
work=$(mktemp -d)
for f in "$CPP"/regression/data/d*; do cp "$f" "$work/$(basename "$f").pdb"; done
"$STOCK" createdb "$work"/*.pdb "$work/db" --threads 1 -v 1
python3 tools/scores.py "$CARGO_TARGET_DIR/release/examples/probe" "$work/db"
```

The feature-off binary fails the input/guide check and its probe fails the
score check. The experiment passes both and matches both TIM FASTAs exactly.
Run the remaining strict regression separately. It currently exits nonzero
for the experiment and passes with the stock binary as its own control.

```bash
python3 tools/stock_pair.py "$STOCK" "$candidate" "$CPP"
```

Local release tests passed 14/14 with features off and 18/18 with both on.
GPU execution, native 16-core performance and the historical globins26 hashes
remain unqualified. The original ordered manifest and hash recipe were unavailable.
The five-domain and nine-globin panels are independent reproductions of the gap.
