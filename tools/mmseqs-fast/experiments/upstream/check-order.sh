#!/usr/bin/env bash
# Independent diagnostic. Never adjust a benchmark's output or timings.
set -euo pipefail
export LC_ALL=C OMP_DYNAMIC=FALSE CUDA_VISIBLE_DEVICES=""
unset RUNNER MMSEQS_NUM_THREADS
if (( $# != 7 )); then
    echo "usage: bash check-order.sh EXE WORKFLOW QUERY TARGET THREADS SERIAL_STOCK_M8 NEW_DIR" >&2
    exit 2
fi
exe=$1 mode=$2 query=$3 target=$4 threads=$5 serial=$6 out=$7
case "$mode" in
    easy-linsearch) flags=(--seed-sub-mat blosum62.out) ;;
    easy-search) flags=(--prefilter-mode 0) ;;
    *) echo "Unsupported workflow" >&2; exit 2 ;;
esac
[[ $threads =~ ^[1-9][0-9]*$ && -s $serial ]] || exit 2
mkdir "$out"
tmp=$(mktemp -d "$out/tmp.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export OMP_NUM_THREADS=$threads
"$exe" "$mode" "$query" "$target" "$out/raw.m8" "$tmp/work" --threads "$threads" \
    --remove-tmp-files 0 "${flags[@]}" > "$out/search.log" 2>&1
db="$tmp/work/latest"
# Use every query in this binary's own result index, including queries without hits.
# No IDs, scores or ordering decisions are read from the reference file.
cut -f1 "$db/result.index" > "$tmp/keys"
[[ -s $tmp/keys ]]
sort -n -u -c "$tmp/keys"
export OMP_NUM_THREADS=1
"$exe" createsubdb "$tmp/keys" "$db/result" "$tmp/packed" > "$out/pack.log" 2>&1
"$exe" convertalis "$db/query" "$db/target" "$tmp/packed" "$out/ordered.m8" \
    --threads 1 > "$out/export.log" 2>&1
sha256sum "$out/raw.m8" "$out/ordered.m8" "$serial" > "$out/sha256.txt"
# Guard against any change to hits or their multiplicities before checking bytes.
sort -T "$tmp" "$out/raw.m8" > "$tmp/raw.sorted"
sort -T "$tmp" "$out/ordered.m8" > "$tmp/ordered.sorted"
cmp "$tmp/raw.sorted" "$tmp/ordered.sorted" || exit 3
cmp "$out/ordered.m8" "$serial" || exit 3
echo "Ordered export matches serial stock. Raw parallel output retained."
