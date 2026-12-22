#!/usr/bin/env bash
# run_case.sh BIN OUTDIR NAME -- <cd-hit args without -o>
# Runs one clustering job under /usr/bin/time and records wall seconds and peak RSS.
set -euo pipefail
bin=$1; outdir=$2; name=$3; shift 3
[[ $1 == -- ]] && shift
mkdir -p "$outdir"
/usr/bin/time -f "%e %M" -o "$outdir/$name.time" "$bin" "$@" -o "$outdir/$name" > "$outdir/$name.log" 2>&1
read -r secs kb < "$outdir/$name.time"
nrep=$(grep -c '^>' "$outdir/$name" || true)
echo "$name wall_s=$secs rss_kb=$kb reps=$nrep"
