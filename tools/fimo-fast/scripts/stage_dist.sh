#!/usr/bin/env bash
# Stage a self-contained release bundle (bin/, lib/, include/, wrappers/, LICENSE, README.md, SHA256SUMS).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
dist="${1:?usage: stage_dist.sh <dist_dir> <binary_path> [cuda_lib_dir]}"
bin_src="${2:?missing binary path}"
lib_src="${3:-}"

mkdir -p "$dist"/{bin,lib,include,wrappers}
install -m 0755 "$bin_src" "$dist/bin/fimo-fast"
ln -sf fimo-fast "$dist/bin/fimo"
ln -sf fimo-fast "$dist/bin/mast"

if [[ -n "$lib_src" ]]; then
  for so in libfimo_fast_cuda.so libfimo_fast_cuda_cu12.so; do
    if [[ -f "$lib_src/$so" ]]; then
      install -m 0755 "$lib_src/$so" "$dist/lib/$so"
    fi
  done
fi

install -m 0644 "$here/include/fimo_fast_cuda.h" "$dist/include/fimo_fast_cuda.h"
install -m 0755 "$here/wrappers/fimo" "$dist/wrappers/fimo"
install -m 0755 "$here/wrappers/mast" "$dist/wrappers/mast"
install -m 0644 "$here/LICENSE" "$dist/LICENSE"
install -m 0644 "$here/README.md" "$dist/README.md"

(
  cd "$dist"
  find bin lib include wrappers LICENSE README.md -type f | sort | xargs sha256sum > SHA256SUMS
)
chmod -R a+rX "$dist"
echo "staged release bundle in $dist"
