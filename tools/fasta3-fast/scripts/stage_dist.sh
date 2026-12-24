#!/usr/bin/env bash
# Stage verified dist bundle with bin/, lib/, wrappers/, LICENSE, README.md, SHA256SUMS.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
bin_src="${1:?usage: stage_dist.sh <fasta3-fast-bin> <cuda-lib-dir> <dist-dir>}"
lib_dir="${2:?}"
dist="${3:?}"

rm -rf "$dist"
mkdir -p "$dist/bin" "$dist/lib" "$dist/wrappers" "$dist/include"

cp "$bin_src" "$dist/bin/fasta3-fast"
chmod 755 "$dist/bin/fasta3-fast"

cp "$lib_dir/libfasta3_fast_cuda.so" "$dist/lib/"
cp "$lib_dir/libfasta3_fast_cuda_cu12.so" "$dist/lib/"
chmod 755 "$dist/lib/"*.so

cp "$here/include/fasta3_fast_cuda.h" "$dist/include/"
for w in ssearch ssearch34 fasta3 fasta34; do
  cp "$here/wrappers/$w" "$dist/wrappers/$w"
  chmod 755 "$dist/wrappers/$w"
done

cp "$here/LICENSE" "$dist/LICENSE"
cp "$here/README.md" "$dist/README.md"

(
  cd "$dist"
  sha256sum \
    bin/fasta3-fast \
    lib/libfasta3_fast_cuda.so \
    lib/libfasta3_fast_cuda_cu12.so \
    include/fasta3_fast_cuda.h \
    wrappers/ssearch \
    wrappers/ssearch34 \
    wrappers/fasta3 \
    wrappers/fasta34 \
    LICENSE \
    README.md > SHA256SUMS
  sha256sum -c SHA256SUMS
)
echo "staged dist bundle at: $dist"
