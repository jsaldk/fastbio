#!/usr/bin/env bash
set -euo pipefail
bin="${1:?usage: stage_dist.sh <binary> <cuda_lib_dir> <dist_dir>}"
libdir="${2:?usage: stage_dist.sh <binary> <cuda_lib_dir> <dist_dir>}"
dist="${3:?usage: stage_dist.sh <binary> <cuda_lib_dir> <dist_dir>}"
here="$(cd "$(dirname "$0")/.." && pwd)"

rm -rf "$dist"
mkdir -p "$dist/bin" "$dist/lib" "$dist/wrappers"
cp "$bin" "$dist/bin/deltablast-fast"
chmod 755 "$dist/bin/deltablast-fast"

for so in libdeltablast_fast_cuda.so libdeltablast_fast_cuda_cu12.so; do
  if [ -f "$libdir/$so" ]; then
    cp "$libdir/$so" "$dist/lib/$so"
    chmod 755 "$dist/lib/$so"
  fi
done

cp "$here/wrappers/deltablast" "$dist/wrappers/deltablast"
chmod 755 "$dist/wrappers/deltablast"
cp "$here/LICENSE" "$dist/LICENSE"
if [ -f "$here/README.md" ]; then
  cp "$here/README.md" "$dist/README.md"
fi

(cd "$dist" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
chmod -R a+rX "$dist"
echo "staged: $dist"
