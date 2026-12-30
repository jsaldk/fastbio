# mafft-fast Agent Guide

## Build & Verify

- Default release build (unchanged): `cargo build --release --bin mafft-fast --locked`
- Opt-in BloodRust build (PIE + `panic = "unwind"` + native CPU + strict `-C target-feature=-fma`):
  `RUSTFLAGS="-C target-cpu=native -C target-feature=-fma" cargo build --profile bloodrust --bin mafft-fast --locked`
- Workspace test & differential oracle suite: `cargo test --workspace --locked`
- BloodRust diagnostics:
  - `cargo bloodrust score --json`
  - `cargo bloodrust audit --strict --json`
  - `cargo bloodrust gate --json`
  - `cargo bloodrust perf --json -- ./target/bloodrust/mafft-fast --thread 16 --retree 2 --maxiterate 0 --quiet INPUT.fa`
- End-to-end 4-arm evaluation:
  `python3 bloodrust_eval.py --help`
