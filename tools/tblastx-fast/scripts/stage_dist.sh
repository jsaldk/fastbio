#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
dist="${1:?usage: stage_dist.sh <dist_dir> <bin_path> <lib_dir>}"
bin="${2:?missing bin_path}"
libdir="${3:?missing lib_dir}"

rm -rf "$dist"
mkdir -p "$dist/bin" "$dist/lib" "$dist/wrappers"
cp "$bin" "$dist/bin/tblastx-fast"
chmod 755 "$dist/bin/tblastx-fast"

cp "$libdir/libtblastx_fast_cuda.so" "$dist/lib/libtblastx_fast_cuda.so"
cp "$libdir/libtblastx_fast_cuda_cu12.so" "$dist/lib/libtblastx_fast_cuda_cu12.so"
chmod 755 "$dist/lib/libtblastx_fast_cuda.so" "$dist/lib/libtblastx_fast_cuda_cu12.so"

cp "$here/wrappers/tblastx" "$dist/wrappers/tblastx"
chmod 755 "$dist/wrappers/tblastx"

cp "$here/LICENSE" "$dist/LICENSE"
cp "$here/README.md" "$dist/README.md"

(
  cd "$dist"
  sha256sum bin/tblastx-fast lib/libtblastx_fast_cuda.so lib/libtblastx_fast_cuda_cu12.so wrappers/tblastx LICENSE README.md > SHA256SUMS
  sha256sum -c SHA256SUMS
)
echo "staged dist at $dist"
