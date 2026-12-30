# famsa-fast Agent Guide

## Build & Verify

- Default release build (unchanged): `cargo build --release --locked`
- Opt-in BloodRust build (PIE + `panic = "unwind"` + fat LTO + native CPU + `-C target-feature=-fma`):
  `FAMSA_SKIP_CUDA=1 RUSTFLAGS="-C target-cpu=native -C target-feature=-fma" cargo build --profile bloodrust --locked`
- Test & parity oracle suite: `FAMSA_SKIP_CUDA=1 cargo test --locked`
- BloodRust diagnostics:
  - `cargo bloodrust score --json`
  - `cargo bloodrust audit --strict --json`
  - `cargo bloodrust gate --json`
  - `cargo bloodrust perf --json -- ./target/bloodrust/famsa-fast -t 16 INPUT.fa /dev/null`
- End-to-end evaluation:
  `python3 bloodrust_eval.py --help`
