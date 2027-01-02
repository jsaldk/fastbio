# FastBio catalog discovery

The Rust backport cut `fastbio list --all` from **3.75 to 2.98 ms** on a synthetic mixed installation. A second run measured **4.43 to 3.60 ms**. Only listings benefit. None of the underlying tools ran, and this experiment makes no claim about their throughput.

## What changed

The launcher checks the same installation roots many times. A Blood prototype batches binary and CUDA file discovery for the visible catalog. Rust supplies the executable directory, repository root, search path, and tool metadata. Blood checks file types and returns a status per row. Rust prints the original table.

The opt-in Rust backport saves the executable path once, lazily resolves the root and search directories once per listing, drops duplicate and missing search directories, and skips CUDA probes for missing binaries. Lookup precedence stays intact. The patch has no Blood runtime dependency. It also affects the catalog drawn by the general `info` command, which was not timed.

## Results

Median paired speedups over the unmodified command for `list --all`. Each cell gives the first run and a repeat in a different randomized order.

| Mock installation | Blood | Rust backport |
|---|---:|---:|
| Empty, no checkout | 1.92× / 1.98× | 2.04× / 2.13× |
| Empty checkout | 1.75× / 1.70× | 1.73× / 1.88× |
| Mixed | 1.23× / 1.26× | 1.25× / 1.29× |
| All binaries, partial CUDA | 1.19× / 1.18× | 1.27× / 1.29× |
| Fully bundled | 1.02× / 0.96× | 1.10× / 1.08× |

The mixed layout had 42 missing, 39 CPU-only and 32 GPU-labelled entries. CUDA files were empty markers. A direct Rust control that only memoized the repository root already achieved 1.80× / 1.86× with no checkout and 1.05× / 1.02× on the mixed layout. This favors eliminating repeated work. The native Blood prototype added overhead in the fully bundled repeat. The Rust backport saved only 0.04 and 0.13 ms by the individual medians in that layout.

## Checks and limitations

- All ten listings matched byte for byte per run. Both the featured list (61) and full list (113) were checked under five layouts.
- Four builds each routed 113 canonical names and 113 aliases to shell stubs. All 904 invocations per run preserved the target basename, opaque argument bytes, empty arguments, and exit status 23.
- The Rust backport also matched the original with non-UTF-8, empty and unset PATH. The experimental Blood bridge expects UTF-8 test paths and a defined PATH. Its representation is suitable for the controlled Linux fixtures only.
- Each run used 41 randomized paired rounds following two warmups per command and build on one logical CPU. Timings include process startup, dynamic linking and rendering to a null sink. Checks captured the complete output separately. Speedups are medians of paired ratios and can differ from ratios of medians. JSON bounds are the 2.5th and 97.5th percentiles from 5,000 bootstrap medians of those ratios.
- These warm, local, disposable filesystem measurements depend on directory depth, path layout and host load. Both runs used the same host. A listing assumes the environment and directory availability remain stable during that call. Remote mounts, unusual permissions and concurrent installation changes need separate qualification.

## Replay

Use a clean FastBio checkout at `262b2dca8e17850554d390925573c661264e8fc5`. The Linux replay uses Python 3, Git, Rust/Cargo 1.101.0, Blood 0.0.24 and Clang 19. Run from this directory. The script chooses the first permitted CPU by default. Set `CPU=3` if that CPU is available. The builds use isolated copies and offline Cargo.

```sh
python3 replay.py /path/to/fastbio
mv replay.json first-run.json
ORDER_SEED=614921 python3 replay.py /path/to/fastbio
```

The supplied `results.json` and `repeat.json` hold raw samples, medians, ratios, parity digests and tool versions. Build labels are `orig` (unchanged), `root` (root-only control), `blood` (shared-library experiment), and `back` (Rust backport). The script runs the Blood unit test and Rust binary unit tests with the feature off and on.

For an isolated Rust-only trial, apply `catalog-snapshot.patch` at the repository root in a disposable checkout, then use the following commands.

```sh
cargo test --manifest-path cli/Cargo.toml --release --locked --offline --bins --features catalog-snapshot
cargo build --manifest-path cli/Cargo.toml --release --locked --offline --features catalog-snapshot
cli/target/release/fastbio list --all
```
