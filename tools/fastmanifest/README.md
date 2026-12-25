# fastmanifest

Deterministic, bounded-concurrency SHA-256 directory manifest hasher, differ, and verifier written in dependency-free standard-library Rust (`MIT` licensed).

Built for verifying and diffing large trees of small files where serial `stat`/`open`/`read`/checksum pipelines (`find | sort | xargs sha256sum` or `rsync -rlDHnc`) stall on per-file metadata latency.

## License

MIT License. See [LICENSE](LICENSE).

## Usage

```text
fastmanifest hash [OPTIONS] <dir>
fastmanifest diff [OPTIONS] <manifest_or_dir_a> <manifest_or_dir_b>
fastmanifest verify [OPTIONS] <manifest> <dir>

COMMANDS:
  hash      Walk <dir> and emit sorted size, mtime_ns, sha256, relpath records
  diff      Compare two manifests or directories (added/removed/size/hash)
  verify    Verify <dir> matches all size and SHA-256 entries in <manifest>

OPTIONS:
  --threads N          Worker threads (default min(ncpus, 8), max 32)
  --format tsv|json    Output format for hash (default: tsv)
  --out FILE           Write hash output to FILE instead of stdout
  --follow-symlinks    Follow symbolic links when walking directories
  -V, --version        Print version and exit
  -h, --help           Print help and exit
```

Default behavior skips symbolic links and special files, records regular files only, and sorts deterministically by UTF-8 byte order of relative POSIX path. Each worker opens a file once and reads `size` and `mtime_ns` via `fstat` on the open descriptor before streaming into FIPS 180-4 SHA-256 with a reusable 64 KiB buffer.

Both `diff` and `verify` accept either TSV or JSON manifests produced by `fastmanifest hash`. Exit status is `0` when clean/identical, `1` when differences or mismatches are found, and `2` on CLI or I/O error.

## Manifest Formats

TSV (default):

```text
size	mtime_ns	sha256	relpath
4266	1766660000000000000	c5639646...	sub_00/item_00000.pdb
```

JSON (`--format json`):

```json
{
  "version": "0.1.0",
  "root": "src",
  "files": [
    {"size":4266,"mtime_ns":1766660000000000000,"sha256":"c5639646...","relpath":"sub_00/item_00000.pdb"}
  ]
}
```

## Build

```sh
cargo build --release --offline
cargo clippy --all-targets --offline -- -D warnings
cargo test --release --offline
```

For reproducible path-clean release builds, set `--remap-path-prefix` via `RUSTFLAGS` to replace the local source directory prefix with `/build`.

## Benchmark

Measured warm-cache on a local synthetic tree of **10,000 small PDB-like files** (~4.2 KiB each, 42,663,696 bytes total, nested across 100 subdirectories, 3 repetitions each):

```text
Method                               Median (s)   Min-Max (s)     Files/s   Peak RSS   vs xargs sha256sum
---------------------------------------------------------------------------------------------------------
find | LC_ALL=C sort | xargs sha256sum     0.38     0.36-0.41      26,316    3.0 MiB                 1.00x
rsync -rlDHnc --dry-run                    0.27     0.26-0.28      37,037    4.0 MiB                 1.41x
fastmanifest hash --threads 1              0.32     0.32-0.36      31,250    5.0 MiB                 1.19x
fastmanifest hash --threads 8              0.06     0.06-0.07     166,667    4.0 MiB                 6.33x
fastmanifest hash --threads 16             0.04     0.04-0.05     250,000    4.0 MiB                 9.50x
```

All 10,000/10,000 SHA-256 digests matched `sha256sum` verbatim, and `--threads 1`, `8`, and `16` produced byte-identical manifests. Peak RSS for the shell pipeline reflects the parent shell process only. On high-latency network filesystems, bounded concurrency (`--threads 8` to `16`) overlaps per-file `open`/`fstat`/`read` round trips while capping metadata load.
