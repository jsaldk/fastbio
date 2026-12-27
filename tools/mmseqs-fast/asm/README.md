# MMseqs CPU diagonal kernels

The Linux x86-64 assembly file provides three independent System V functions.
It requires no runtime library. Build it directly with GNU as.

```sh
as --64 -o diag.o asm/diag.s
nm --undefined-only diag.o
```

The object should contain no undefined symbols. Residues must be integers
0 through 20, as encoded by this crate. A profile holds 21 signed bytes per
query position including the composition correction. Each input must cover
its declared span. Callers must bound the uncapped sums to signed 32 bits.

- `mmsf_diag_single_asm` takes the profile, target and signed 32-bit overlap
  length. It returns the uncapped best local ungapped score for that span.
- `mmsf_diag_batch8_asm` requires AVX2. It takes one profile,
  eight target pointers, eight signed 32-bit lengths and an eight-byte
  destination. It transposes whole 8 × 8 blocks and handles every remaining
  lane independently. Zero-length lanes may use null pointers. Scores are
  clipped at 255 for prefilter ranking. The single kernel handles rescoring.
- `mmsf_reverse_asm` takes two encoded sequences, their overlap length
  (size_t), the 21 × 21 signed 16-bit substitution matrix and two writable
  size_t values. It returns the best score and writes start and length,
  preserving the first maximum. The caller handles wrapped diagonal offsets.

## End-to-end test from tools/mmseqs-fast

```sh
cargo test --locked --release --features asm-diag --lib
cargo test --locked --release --features asm-diag --test linsearch_stock \
    --test linsearch_limit --test linsearch_mask --test linsearch_swap
cargo build --locked --release --target-dir target/reference
cargo build --locked --release --features asm-diag --target-dir target/assembly
```

Use the same inputs and separate fresh scratch directories with both binaries.
Use `easy-search --prefilter-mode 0` on an AVX2 CPU for the diagonal prefilter.
Use `FASTBIO_LINSEARCH_STOCK=1` with `easy-linsearch --seed-sub-mat blosum62.out`
for the reverse exclusion step from PR #75. Select CPU execution.
Check each raw output with cmp against the reference build using identical
options. Compare separately against stock MMseqs2 using the checks in PR #74.

The feature replaces these score calculations only. The existing Rust program
still manages input, indexing, seed selection, alignment and reporting.
Its default build and scheduling behavior are unchanged.
