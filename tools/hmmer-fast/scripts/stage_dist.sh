#!/bin/bash
# Stage a self-contained distribution:
#   <dist>/bin/hmmer-fast, <dist>/bin/{hmmsearch,hmmscan,hmmpress} (wrappers),
#   <dist>/bin/libhmmer_fast_cuda{,_cu12}.so (dlopen'ed CUDA backends), <dist>/lib/libhmmer_fast.so (C ABI)
# usage: stage_dist.sh <dist> <cargo_target_dir> [cuda13_root] [cuda12_root]
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
dist="${1:?usage: stage_dist.sh <dist> <cargo_target_dir> [cuda13_root] [cuda12_root]}"
tgt="${2:?cargo target dir}"
mkdir -p "$dist/bin" "$dist/lib"
(cd "$here" && CARGO_TARGET_DIR="$tgt" cargo build --release)
install -m 755 "$tgt/release/hmmer-fast" "$dist/bin/hmmer-fast"
install -m 755 "$tgt/release/libhmmer_fast.so" "$dist/lib/libhmmer_fast.so"
bash "$here/scripts/build_cuda.sh" "$dist/bin" "${3:-/usr/local/cuda-13}" "${4:-/usr/local/cuda-12}"
for w in hmmsearch hmmscan hmmpress; do install -m 755 "$here/wrappers/$w" "$dist/bin/$w"; done
echo "== ldd"; for f in "$dist/bin/hmmer-fast" "$dist/lib/libhmmer_fast.so" "$dist"/bin/*.so; do echo "$f:"; ldd "$f" | sed 's/^/   /'; done
