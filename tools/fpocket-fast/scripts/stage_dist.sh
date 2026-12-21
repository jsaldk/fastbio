#!/bin/bash
# Build and stage a relocatable release:
#   <dist>/bin/fpocket-fast, <dist>/lib/libfpocket_fast_cuda{,_cu12}.so,
#   <dist>/include/*.h, <dist>/wrappers/fpocket, LICENSE, README.md, SHA256SUMS
# usage: scripts/stage_dist.sh <dist_dir>   (CARGO_TARGET_DIR is honoured)
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
dist=${1:?usage: stage_dist.sh <dist_dir>}
cd "$here"
export RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$here=fpocket-fast --remap-path-prefix=$HOME=~"
cargo build --release
tgt=${CARGO_TARGET_DIR:-$here/target}
rm -rf "$dist"
mkdir -p "$dist"/{bin,lib,include,wrappers}
install -m 755 "$tgt/release/fpocket-fast" "$dist/bin/"
scripts/build_cuda.sh "$dist/lib"
install -m 644 csrc/fpf_mc.h cuda/fpocket_fast_cuda.h "$dist/include/"
install -m 755 wrappers/fpocket "$dist/wrappers/"
install -m 644 LICENSE README.md "$dist/"
(cd "$dist" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
echo "staged $dist"
