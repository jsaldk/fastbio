#!/usr/bin/env bash
# Matched CPU benchmark + parity: upstream `bwa mem` vs `bwamem-fast mem --device cpu`
# on the same machine, same index, same reads, same thread count.
# Usage: cpu_bench.sh <workdir> <upstream_bwa> <bwamem_fast> <threads> <ref.fa> <r1.fq> [r2.fq]
# Writes <tag>.sam / <tag>.err into <workdir> and prints wall/RSS/parity lines.
set -euo pipefail
W=${1:?workdir}; UP=${2:?upstream bwa}; ME=${3:?bwamem-fast}; T=${4:?threads}; REF=${5:?ref}; shift 5
mkdir -p "$W"; cd "$W"
export CUDA_VISIBLE_DEVICES=
lscpu | grep -m1 "Model name" || true
echo "threads=$T ref=$REF reads=$*"
"$ME" --info
timed() {  # tag cmd...
  local tag=$1; shift
  /usr/bin/time -f "$tag wall=%e user=%U sys=%S maxrss_kb=%M" "$@" > "$tag.sam" 2> "$tag.err"
  grep -E "wall=" "$tag.err"
}
nd() { diff <(grep -v '^@' "$1") <(grep -v '^@' "$2") | grep -c '^[<>]' || true; }
reads=("$@")
for m in se pe; do
  if [[ $m == se ]]; then r=("${reads[0]}"); else [[ ${#reads[@]} -ge 2 ]] || continue; r=("${reads[@]:0:2}"); fi
  timed "up_$m" "$UP" mem -t "$T" "$REF" "${r[@]}"
  timed "me_$m" "$ME" mem -t "$T" --device cpu "$REF" "${r[@]}"
  echo "parity $m cpu-vs-upstream: $(nd "up_$m.sam" "me_$m.sam") diff lines of $(grep -vc '^@' "up_$m.sam") records"
done
