# fasttree-fast Agent Guide

## Build & Verify

- Default release build (unchanged): `cargo build --release --locked`
- Opt-in BloodRust build (PIE + `panic = "unwind"` + native CPU + strict `-C target-feature=-fma`):
  `RUSTFLAGS="-C target-cpu=native -C target-feature=-fma" cargo build --profile bloodrust --locked`
- Test & differential parity suite: `cargo test --locked`
- BloodRust diagnostics:
  - `cargo bloodrust score --json`
  - `cargo bloodrust audit --strict --json`
  - `cargo bloodrust gate --json`
  - `cargo bloodrust perf --json -- ./target/bloodrust/fasttree-fast -quiet -nosupport INPUT.fa`
- End-to-end evaluation:
  `python3 bloodrust_eval.py --help`
