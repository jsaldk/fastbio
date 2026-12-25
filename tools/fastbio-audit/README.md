# fastbio-audit

Single-pass release artifact auditor written in dependency-free standard-library Rust (`MIT` licensed).

For each regular file, `fastbio-audit` maps the file once (with a 1 MiB streaming fallback if `mmap` fails) and computes:

- SHA-256 hex digest (FIPS 180-4).
- ELF64 little-endian `PT_DYNAMIC` / `DT_NEEDED` shared-library list via `PT_LOAD` address translation, flagging libraries outside the minimal system allowlist (`libc`, `libm`, `libgcc_s`, `libpthread`, `libdl`, `librt`, `ld-linux-`).
- Case-insensitive ASCII printable string leak count (`>= 4` bytes, matching GNU `strings | grep -ciE`) with up to 5 sample hits.
- Optional `SHA256SUMS` verification per target directory (mismatches, missing entries, and untracked regular files; strips leading `./` and `*`).

## License

MIT License. See [LICENSE](LICENSE).

## Usage

```text
fastbio-audit [OPTIONS] <dir_or_file>...

OPTIONS:
  --json                Emit machine-readable JSON report
  --verify-sha256sums   Validate <dir>/SHA256SUMS against computed hashes
  --allow-cuda          Allow CUDA runtime/toolkit DT_NEEDED libraries
  --pattern SPEC        Case-insensitive '|' or ','-separated leak patterns
  -V, --version         Print version and exit
  -h, --help            Print help and exit
```

Exit status is `0` when all checks pass (`leaks=0`, `extra_ldd=0`, and `SHA256SUMS` clean if requested), `1` when any check fails, and `2` on CLI or I/O error.

## Build

```sh
cargo build --release --offline
cargo clippy --all-targets --offline -- -D warnings
cargo test --release --offline
```

For reproducible path-clean release builds, set `--remap-path-prefix` via `RUSTFLAGS` to replace the local source directory prefix with `/build`.

## Benchmark

Measured warm-cache on a local scratch copy of 10 release directories (72 regular files, 19.91 MiB total), comparing a shell loop invoking `sha256sum`, `ldd`, and `strings | grep -ciE` against `fastbio-audit --json --verify-sha256sums`:

```text
Method                           Median (s)   Min-Max (s)    Peak RSS   execve   Read passes
--------------------------------------------------------------------------------------------
shell (sha256sum+ldd+strings)        1.2291   1.1832-1.2387   3.00 MiB      613           3x
fastbio-audit (single-pass)          0.1632   0.1593-0.1775   5.86 MiB        1           1x
```

Result: **7.53x faster**, **613x fewer `execve` calls**, and exact parity across all 72 files (0 SHA-256 mismatches, 0 ELF64 `DT_NEEDED` mismatches, 0 leak-count mismatches). Peak RSS for the shell baseline reflects the parent shell process only.
