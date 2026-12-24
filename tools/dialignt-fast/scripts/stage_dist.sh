#!/usr/bin/env bash
# Stage verified dist bundle with bin/, lib/, include/, wrappers/, LICENSE, README.md, SHA256SUMS.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
bin_src="${1:?usage: stage_dist.sh <dialignt-fast-bin> <cuda-lib-dir> <dist-dir>}"
lib_dir="${2:?}"
dist="${3:?}"

rm -rf "$dist"
mkdir -p "$dist/bin" "$dist/lib" "$dist/include" "$dist/wrappers"

cp "$bin_src" "$dist/bin/dialignt-fast"
chmod 755 "$dist/bin/dialignt-fast"

cp "$lib_dir/libdialignt_fast_cuda.so" "$dist/lib/"
cp "$lib_dir/libdialignt_fast_cuda_cu12.so" "$dist/lib/"
chmod 755 "$dist/lib/"*.so

cp "$here/include/dialignt_fast_cuda.h" "$dist/include/"
cp "$here/wrappers/dialign-t" "$dist/wrappers/dialign-t"
chmod 755 "$dist/wrappers/dialign-t"

cp "$here/LICENSE" "$dist/LICENSE"
cp "$here/README.md" "$dist/README.md"

(
  cd "$dist"
  sha256sum \
    bin/dialignt-fast \
    lib/libdialignt_fast_cuda.so \
    lib/libdialignt_fast_cuda_cu12.so \
    include/dialignt_fast_cuda.h \
    wrappers/dialign-t \
    LICENSE \
    README.md > SHA256SUMS
  sha256sum -c SHA256SUMS
)
echo "staged dist bundle at: $dist"
