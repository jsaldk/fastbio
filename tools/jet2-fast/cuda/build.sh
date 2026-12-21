#!/usr/bin/env bash
# Linux. The stock CPU build stays independent of CUDA.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --offline --locked --release --target-dir target/cpu
cargo test --offline --locked --release --target-dir target/cpu
mkdir -p target/cuda/release
lib="$PWD/target/cuda/release"
nvcc -std=c++17 -O3 -arch="${CUDA_ARCH:-native}" -Xcompiler=-fPIC --shared \
  cuda/pairs.cu -o "$lib/libjet2_pairs.so"
export RUSTFLAGS="${RUSTFLAGS:-} -Lnative=$lib -Clink-arg=-Wl,-rpath,\$ORIGIN"
cargo build --offline --locked --release --features cuda --target-dir target/cuda
LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}" \
  cargo test --offline --locked --release --features cuda --target-dir target/cuda
python3 cuda/test_benchmark.py
python3 cuda/check_pairs.py "$lib/libjet2_pairs.so"
