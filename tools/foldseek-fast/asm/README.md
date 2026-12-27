# CPU 3Di scores in handwritten x86-64

Both symbols in ungapped.S use the Linux System V ABI and have no external dependencies. The mode 1 routine requires AVX2. All inputs are read-only except the caller-provided private scratch. No heap, system calls or locks are used inside either routine.

- `int fs_asm_score(const uint8_t *lin, size_t qlen, uint8_t bias, const uint8_t *target, size_t tlen, uint8_t *work)` reads a contiguous 21 by qlen matrix of biased bytes. Each target code selects one profile row. Each cell adds the previous diagonal score with unsigned byte saturation, then subtracts the bias with a floor at zero. Supply qlen + 1 scratch bytes per worker. No alignment or padding is required.
- `int fs_asm_diagonal(const int8_t *prof, size_t qlen, const uint8_t *target, size_t tlen, int32_t diag)` consumes the signed qlen by 21 seed profile used by mode 0. Positive offsets advance the query. The running signed score uses a floor at zero. Use lengths whose score fits int32. Both routines return zero for empty overlap and -1 for an invalid target code encountered in the scan.

## Build and validate

Run from tools/foldseek-fast on a Linux AVX2 node.

```bash
as --64 asm/ungapped.S -o "$WORK/ungapped.o"
nm -u "$WORK/ungapped.o"
cargo test --locked --offline --features asm-3di
cargo build --release --locked --offline --features asm-3di
```

The feature selects these kernels in the existing multithreaded CPU prefilters. Mode 0 may take the small-database exhaustive shortcut for 512 or fewer targets. Use a larger database to exercise both paths. Profile construction, input loading, hit selection, gapped alignment and output remain in the existing implementation. The stock build, GPU paths and default settings stay unchanged. These routines alone do not provide full Foldseek CLI compatibility.

## End-to-end replay

Inside a single shared-memory SGE or Slurm allocation, supply absolute query and target structure inputs or compatible on-disk database prefixes, a fresh output directory and the assigned thread count. Omit the final argument to compare only against the existing native implementation. Record the input release, checksums and hardware alongside the run.

```bash
bash asm/replay.sh "$QUERY" "$TARGET" "$OUT" 16 "$STOCK_FOLDSEEK"
```

The script uses GNU time to record elapsed seconds and process peak RSS in KiB. Round zero warms the caches. Compute medians over rounds 1 to 4, using the same mode and thread count. The native and assembly builds swap order every round. A stock comparison uses the unmodified stock executable with the same search flags. The FastBio and stock defaults may produce different results. A byte mismatch against either reference or the fixed native warm-up exits 3. Row equality preserves duplicates and is diagnostic only. Retain the raw files and logs for any failed comparisons. Do not claim a parity-qualified speedup on a failing arm.

## Standalone test inputs from real structure databases

The following helper only prepares FASTAs for independent scorers. It reads uncompressed Foldseek _ss database files or numbered shards directly, retains _ss.index order and numeric keys, and omits the database terminator. It never writes to the source files. Keep lower-case mask marks for seed filtering. For an uppercase-only ungapped scorer, add --uppercase to both exports.

```bash
python3 -B asm/test_export_3di.py
python3 -B asm/export_3di.py "${QUERY_DB}_ss" "$WORK/query.3di.fa"
python3 -B asm/export_3di.py "${TARGET_DB}_ss" "$WORK/target.3di.fa"
sha256sum "$WORK/query.3di.fa" "$WORK/target.3di.fa"
```

These files contain 3Di symbols, not amino-acid sequences. They are unsuitable as structural inputs to easy-search. The end-to-end replay still needs the actual structures or complete Foldseek database prefixes.
