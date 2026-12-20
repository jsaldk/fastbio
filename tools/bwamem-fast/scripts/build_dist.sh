#!/usr/bin/env bash
# Build the release binary and both CUDA engine libraries and stage a
# self-contained dist/ tree:  bin/ lib/ include/ wrappers/ LICENSE README.md SHA256SUMS
# Usage: build_dist.sh <dist_dir> [cuda13_root] [cuda12_root]
# Set BMF_CUDA_LIBDIR to stage CUDA libraries built elsewhere (scripts/build_cuda.sh)
# instead of compiling them here.
# Build paths are remapped so no build-machine path ends up in the binaries.
set -euo pipefail
DIST=${1:?dist dir}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CARGO_HOME=${CARGO_HOME:-$HOME/.cargo}
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$ROOT/target}
export RUSTFLAGS="-C target-cpu=x86-64-v2 --remap-path-prefix=$CARGO_HOME=/cargo --remap-path-prefix=$ROOT=/src --remap-path-prefix=$HOME=/home"
( cd "$ROOT" && cargo build --release --locked )
rm -rf "$DIST"
mkdir -p "$DIST/bin" "$DIST/lib" "$DIST/include" "$DIST/wrappers"
install -m 755 "$CARGO_TARGET_DIR/release/bwamem-fast" "$DIST/bin/bwamem-fast"
strip "$DIST/bin/bwamem-fast"
if [[ -n ${BMF_CUDA_LIBDIR:-} ]]; then
  install -m 755 "$BMF_CUDA_LIBDIR/libbwamemfast_cuda.so" "$BMF_CUDA_LIBDIR/libbwamemfast_cuda_cu12.so" "$DIST/lib/"
else
  "$ROOT/scripts/build_cuda.sh" "$DIST/lib" "${2:-}" "${3:-}"
fi
install -m 644 "$ROOT/include/bmf_cuda.h" "$DIST/include/"
install -m 755 "$ROOT/wrappers/bwa" "$DIST/wrappers/bwa"
install -m 644 "$ROOT/LICENSE" "$ROOT/README.md" "$DIST/"
( cd "$DIST" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS )
echo "staged $DIST"
