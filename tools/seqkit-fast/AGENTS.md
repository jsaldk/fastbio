# seqkit-fast Agent Guide

## Build & Verify

- Default release build (unchanged): `cargo build --release`
- Opt-in BloodRust build (PIE + `panic = "unwind"` + fat LTO + streaming AVX2):
  `cargo build --profile bloodrust` (note: on AMD EPYC Zen1, portable x86-64 + runtime AVX2 dispatch avoids a 10-13% `zlib-rs` `.gz` inflate regression caused by `-C target-cpu=native` / `znver1`; pass `RUSTFLAGS="-C target-cpu=native -C target-feature=-fma,-bmi2"` only after measuring `.gz` on your host CPU)
- Test & differential oracle suite: `cargo test`
- BloodRust diagnostics:
  - `cargo bloodrust score --json`
  - `cargo bloodrust audit --strict --json`
  - `cargo bloodrust gate --json`
  - `cargo bloodrust perf --json -- ./target/bloodrust/seqkit-fast stats -j 1 INPUT.fa`
- End-to-end 4-arm evaluation & receipt:
  `python3 bloodrust_eval.py --plain INPUT.fa --gz INPUT.fa.gz --out receipts/bloodrust_eval.json`
