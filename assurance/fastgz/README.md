# fastgz assurance pilot

Run from the repository root. All payloads are synthetic. The PR workflow uses
read-only permissions and checksum-pinned GitHub releases. With the tools
installed the checks run locally without a service, dataset, or GPU.
The native CI job uses pinned GitHub commits with the same package versions
and dependency edges as the lockfile. It builds in a temporary directory.
Those sources are not a byte-for-byte verification of registry packages.
Use the cached locked commands below to check a local release build.

## Window conformance

The invariant is that the number of unretired reservations cannot exceed
four times the worker count. With two workers, pause the ordered writer,
complete seven reservations and let both workers observe 7. A separate
unconditional increment admits indices 7 **and 8**, yielding nine reservations
for eight slots. This is a scheduling limit violation, not evidence of corrupt
bytes or a hang. Both decoder paths now only reserve the observed index if
it is still current. The written index only increases, so an old snapshot
can delay a new claim but cannot open extra capacity. As before, error teardown
advances the written index to the total to let waiting threads exit.

- `python3 -B assurance/fastgz/window.py --rust` searches two and three
  workers, checks that the original algorithm violates the bound and replays
  the distinct reservation decisions through the actual Rust helper. Omit
  `--rust` for model-only execution.
- In `assurance/fastgz`, run `java -cp /path/to/tla2tools.jar tlc2.TLC -workers 1 Window`.
  Repeat with AtomicClaim set to FALSE in a copy of the config to obtain the
  original counterexample. CI requires the specific invariant failure.
- The model abstracts channels, ordered buffering, scheduling fairness and
  I/O. It permits delayed retirement and collapses out-of-range fetches.
  It proves neither general liveness nor a bound on total process memory.

## Wire format and execution

- `python3 assurance/fastgz/proof.py` extracts the BSIZE constants and
  checks the size guard and round trip over positive 64-bit lengths using
  local Z3. It tests three seeded defects. `lean assurance/fastgz/proof.lean`
  separately checks the natural-number lemma. Neither verifies the entire codec.
- `python3 -B assurance/fastgz/properties.py --self-test` checks the GNU gzip
  reference, independent BGZF fixtures and eight fault controls. This does
  **not** exercise the fastgz binary.
- With locked dependencies available locally, test the full CLI and isolated
  source mutations. Unexpected build errors, hangs and panics are failures.

```sh
cargo test --manifest-path tools/fastgz/Cargo.toml --locked --offline -j 2
cargo build --manifest-path tools/fastgz/Cargo.toml --locked --offline --release -j 2
python3 -B assurance/fastgz/properties.py --fastgz tools/fastgz/target/release/fastgz --mutate-native
```

## Performance screening

Use a trusted checkout outside either candidate's writable worktree. Run
`python3 -B assurance/fastgz/paired.py --self-test` for real GNU gzip A/A,
or give `--baseline OLD --candidate NEW --threads 4` for fastgz compression.
The 12 alternating AB/BA pairs charge process startup and all pipe I/O.
Output must decompress to the original bytes. A positive screen requires
at least 11/12 ratios above 1.03, both order medians at least 1.03, pooled
speedup at least 1.05 and at most 1% size growth in every pair. These pilot
limits assume independent pairs. Archive the JSON with the host and build
description. Exit 2 withholds the claim. Real timing is kept out of hosted
CI because of scheduling noise. This small compression screen does not
measure decoder performance, validate cluster speedups or promote a release.
