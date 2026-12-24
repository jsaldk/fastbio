#!/usr/bin/env bash
# Stage dist bundle (bin/, lib/, wrappers/, LICENSE, README.md, SHA256SUMS).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
bin_src="${1:?usage: stage_dist.sh <minced-fast-bin> <cuda-lib-dir> <dist-dir>}"
lib_src="${2:?usage: stage_dist.sh <minced-fast-bin> <cuda-lib-dir> <dist-dir>}"
dist="${3:?usage: stage_dist.sh <minced-fast-bin> <cuda-lib-dir> <dist-dir>}"

copy_if_diff() {
  local src="$1" dst="$2" mode="$3"
  if [ ! -e "$dst" ] || [ "$(readlink -f "$src")" != "$(readlink -f "$dst")" ]; then
    cp -f "$src" "$dst"
  fi
  chmod "$mode" "$dst"
}

mkdir -p "$dist/bin" "$dist/lib" "$dist/wrappers"
copy_if_diff "$bin_src" "$dist/bin/minced-fast" 755

if [ -f "$lib_src/libminced_fast_cuda.so" ]; then
  copy_if_diff "$lib_src/libminced_fast_cuda.so" "$dist/lib/libminced_fast_cuda.so" 755
fi
if [ -f "$lib_src/libminced_fast_cuda_cu12.so" ]; then
  copy_if_diff "$lib_src/libminced_fast_cuda_cu12.so" "$dist/lib/libminced_fast_cuda_cu12.so" 755
fi

copy_if_diff "$here/wrappers/minced" "$dist/wrappers/minced" 755
copy_if_diff "$here/LICENSE" "$dist/LICENSE" 644
copy_if_diff "$here/README.md" "$dist/README.md" 644

(
  cd "$dist"
  files=(bin/minced-fast wrappers/minced LICENSE README.md)
  [ -f lib/libminced_fast_cuda.so ] && files+=(lib/libminced_fast_cuda.so)
  [ -f lib/libminced_fast_cuda_cu12.so ] && files+=(lib/libminced_fast_cuda_cu12.so)
  sha256sum "${files[@]}" > SHA256SUMS
)
echo "staged dist bundle at $dist"
