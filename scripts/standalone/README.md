# Standalone native tools

One Linux x86-64 executable per native tool. The ordinary tarball installer remains available. A release must publish the raw asset and its entry in `SHA256SUMS` before `bash install.sh --standalone mmseqs` can work. Missing or invalid assets stop the install. Existing wrappers and libraries from an older installation are left alone.

## Build

Use a complete checkout, Python 3.10+, Rust 1.85+ with Cargo, GNU binutils, a C compiler and the selected tools' normal build prerequisites. Prepare any upstream build data first, including HH-suite and Prodigal data where applicable. Use trusted shims built from the matching sources and ABI. Keep the CUDA 12 and 13 variants in the same directory, or its `bin` and `lib` subdirectories. Use the per-tool CUDA build scripts where provided. The ordinary suite build alone does not produce every variant.

```bash
python3 scripts/build_standalone.py --list
python3 scripts/build_standalone.py --shims /path/to/verified/shims --require-dual mmseqs-fast
python3 scripts/build_standalone.py ufasta-fast
```

Omit tool names to build all native Cargo tools, including the additional tools and source-only utilities. The unified CLI and Python runners are separate. A complete run needs a combined directory of shims. Use a fresh output directory and keep the JSON lines on stdout for artifact sizes, digests and embedded filenames.

- Output is `dist/standalone/<tool>-linux-x86_64`. Include those filenames in the same release checksum manifest as the archives. The installer uses the native executable name, including `mkdssp-fast` for `dssp-fast`.
- CPU-only crates need no shims. A CUDA loader requires at least one recognized library. Use `--require-dual` for release builds with two variants. This checks filenames, not driver compatibility. JET2 uses a single `libjet2_pairs.so` and resolves the optional entry point on demand.
- The builder redirects only the CUDA loader's executable-relative lookup in a disposable copy. It embeds the selected libraries with Rust `include_bytes!` and checks their bytes in the finished executable. Changes to loader structure require review if discovery fails.

## Runtime

The CPU executable runs directly. The first CUDA lookup writes the embedded libraries under a new private directory in `TMPDIR` and lets the existing loader probe its supported versions. The installation can be read-only. Use an absolute, trusted scratch location that permits shared-library loading. A normal exit removes the directory. An abrupt kill can leave temporary files for system cleanup.

Device flags and explicit overrides retain their tool-specific behavior. CPU defaults and automatic fallback remain available where supported. Explicit GPU requests can fail on a CPU machine. NVIDIA drivers, required system runtime libraries, model weights and external data remain separate.

## Verify

```bash
python3 -B -m unittest discover -s tests -v
python3 tests/test_standalone_mmseqs.py \
  release/bin/mmseqs-fast dist/standalone/mmseqs-fast-linux-x86_64 \
  --sidecar release/lib/libmmseqs_fast_cuda.so \
  --sidecar release/lib/libmmseqs_fast_cuda_cu12.so \
  --archive mmseqs-fast-linux-x86_64.tar.gz --tag v3.5.19

# Repeat the length and thread matrix with a 128 MiB address-space limit.
prlimit --as=134217728 --core=0 -- python3 tests/test_standalone_mmseqs.py \
  release/bin/mmseqs-fast dist/standalone/mmseqs-fast-linux-x86_64 --stress
```

For other tools use `scripts/bench_standalone.py RELEASE CANDIDATE CASES.json` with the same options. Supply each shipped sidecar once. The harness compares exit status, both streams and file hashes in clean working directories, alternating order. A case can specify UTF-8 `files`, binary `files_hex`, `stdin`, an expected `exit` and a device `mode`. Strict comparison flags variable timings or path diagnostics for inspection.

Report first and repeat process times separately. Repeats start new processes with potentially warm filesystem caches. Use an in-process benchmark for warm CUDA kernels. Require evidence of real kernel execution in both runs before reporting GPU speed. Verify the mapped library comes from the embedded copy. GPU probing, device visibility and CPU fallback do not count as GPU execution.

Before release, run matched short and long inputs, malformed and truncated data, unavailable drivers, both CUDA versions, concurrent launches and memory limits under a bounded scheduler allocation. Record crashes, timeouts, missing shims and unsupported cases separately. Keep the previous release available until each tool has passed its own checks.
