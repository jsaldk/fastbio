#!/usr/bin/env bash
# Assemble a relocatable distribution:
#   <dist>/bin/{emboss-align-fast,needle,water}
#   <dist>/lib/{libemboss_align_fast.so,libemboss_align_cuda.so,libemboss_align_cuda_cu12.so}
#   <dist>/include/emboss_align_fast.h  <dist>/wrappers/{needle,water}  README.md LICENSE
# Usage: scripts/stage_dist.sh <cargo target/release dir> <cuda build dir> <dist dir>
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
rel=${1:?release dir}; cu=${2:?cuda build dir}; dist=${3:?dist dir}
CUOBJDUMP=${CUOBJDUMP:-cuobjdump}
rm -rf "$dist"; mkdir -p "$dist"/{bin,lib,include,wrappers}
install -m 755 "$rel/emboss-align-fast" "$dist/bin/"
ln -s emboss-align-fast "$dist/bin/needle"; ln -s emboss-align-fast "$dist/bin/water"
install -m 755 "$rel/libemboss_align_fast.so" "$cu/libemboss_align_cuda.so" "$cu/libemboss_align_cuda_cu12.so" "$dist/lib/"
install -m 644 "$here/include/emboss_align_fast.h" "$dist/include/"
install -m 755 "$here/wrappers/needle" "$here/wrappers/water" "$dist/wrappers/"
install -m 644 "$here/README.md" "$here/LICENSE" "$dist/"
strip --strip-unneeded "$dist/bin/emboss-align-fast" "$dist/lib/libemboss_align_fast.so"

allowed='^(linux-vdso\.so\.1|libc\.so\.6|libm\.so\.6|libgcc_s\.so\.1|/lib64/ld-linux-x86-64\.so\.2)$'
for f in "$dist/bin/emboss-align-fast" "$dist"/lib/*.so; do
  echo "== ldd $(basename "$f")"; ldd "$f"
  bad=$(ldd "$f" | awk '{print $1}' | grep -Ev "$allowed" || true)
  [ -z "$bad" ] || { echo "FAIL: $f links $bad" >&2; exit 1; }
done
for f in "$dist"/lib/libemboss_align_cuda*.so; do
  echo "== cuobjdump --list-elf / --list-ptx $(basename "$f")"; "$CUOBJDUMP" --list-elf "$f"; "$CUOBJDUMP" --list-ptx "$f"
done
(cd "$dist" && find . \( -type f -o -type l \) ! -name 'SHA256SUMS*' | sort | xargs sha256sum > SHA256SUMS.tmp && mv SHA256SUMS.tmp SHA256SUMS)
echo "staged $dist"
