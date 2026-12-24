#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
dist="${1:?usage: stage_dist.sh <dist_dir> <bin_path> <lib_dir>}"
bin="${2:?missing bin_path}"
libdir="${3:?missing lib_dir}"

rm -rf "$dist"
mkdir -p "$dist/bin" "$dist/lib" "$dist/wrappers"
cp "$bin" "$dist/bin/psipred-fast"
chmod 755 "$dist/bin/psipred-fast"

cp "$libdir/libpsipred_fast_cuda.so" "$dist/lib/libpsipred_fast_cuda.so"
cp "$libdir/libpsipred_fast_cuda_cu12.so" "$dist/lib/libpsipred_fast_cuda_cu12.so"
chmod 755 "$dist/lib/libpsipred_fast_cuda.so" "$dist/lib/libpsipred_fast_cuda_cu12.so"

for w in psipred psipass2 seq2mtx chkparse; do
  cp "$here/wrappers/$w" "$dist/wrappers/$w"
  chmod 755 "$dist/wrappers/$w"
done

cp "$here/LICENSE" "$dist/LICENSE"
cp "$here/README.md" "$dist/README.md"

(
  cd "$dist"
  sha256sum \
    bin/psipred-fast \
    lib/libpsipred_fast_cuda.so \
    lib/libpsipred_fast_cuda_cu12.so \
    wrappers/psipred \
    wrappers/psipass2 \
    wrappers/seq2mtx \
    wrappers/chkparse \
    LICENSE \
    README.md > SHA256SUMS
  sha256sum -c SHA256SUMS
)
chmod -R a+rX "$dist"
echo "staged dist at $dist"
