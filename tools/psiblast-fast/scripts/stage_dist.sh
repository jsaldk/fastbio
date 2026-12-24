#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
bin="${1:?usage: stage_dist.sh <binary_path> <cuda_lib_dir> <dist_dir>}"
lib_dir="${2:?usage: stage_dist.sh <binary_path> <cuda_lib_dir> <dist_dir>}"
dist="${3:?usage: stage_dist.sh <binary_path> <cuda_lib_dir> <dist_dir>}"

mkdir -p "$dist/bin" "$dist/lib" "$dist/wrappers"
copy_if_diff() {
    local src="$1" dst="$2"
    if [ ! -e "$dst" ] || [ "$(readlink -f "$src")" != "$(readlink -f "$dst")" ]; then
        cp -f "$src" "$dst"
    fi
}
copy_if_diff "$bin" "$dist/bin/psiblast-fast"
chmod 755 "$dist/bin/psiblast-fast"
if [ -f "$lib_dir/libpsiblast_fast_cuda.so" ]; then
    copy_if_diff "$lib_dir/libpsiblast_fast_cuda.so" "$dist/lib/libpsiblast_fast_cuda.so"
    chmod 755 "$dist/lib/libpsiblast_fast_cuda.so"
fi
if [ -f "$lib_dir/libpsiblast_fast_cuda_cu12.so" ]; then
    copy_if_diff "$lib_dir/libpsiblast_fast_cuda_cu12.so" "$dist/lib/libpsiblast_fast_cuda_cu12.so"
    chmod 755 "$dist/lib/libpsiblast_fast_cuda_cu12.so"
fi
copy_if_diff "$here/wrappers/psiblast" "$dist/wrappers/psiblast"
chmod 755 "$dist/wrappers/psiblast"
copy_if_diff "$here/LICENSE" "$dist/LICENSE"
copy_if_diff "$here/README.md" "$dist/README.md"
(cd "$dist" && sha256sum bin/psiblast-fast lib/*.so wrappers/psiblast LICENSE README.md > SHA256SUMS)
echo "staged: $dist"
