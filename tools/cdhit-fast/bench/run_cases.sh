#!/usr/bin/env bash
# run_cases.sh BINDIR OUTDIR THREADS DATADIR [CASE_REGEX] [PARALLEL]
# Runs every case in cases.tsv with BINDIR/<tool> -T THREADS; PARALLEL jobs at once.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bindir=$1; outdir=$2; threads=$3; data=$4; pat=${5:-.}; par=${6:-1}
mkdir -p "$outdir"
grep -v '^#' "$here/cases.tsv" | while IFS=$'\t' read -r name tool args; do
  [[ $name =~ $pat ]] || continue
  args=${args//\{D\}/$data}
  echo "$name" "$tool" "$args"
done | xargs -P "$par" -L 1 bash -c 'name=$0; tool=$1; shift; "'"$here"'/run_case.sh" "'"$bindir"'/$tool" "'"$outdir"'" "${name}_T'"$threads"'" -- "$@" -T '"$threads"
