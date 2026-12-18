#!/usr/bin/env bash
# Matched benchmark: upstream kraken2 vs kraken2-fast on the same inputs,
# threads and DB. Wall time, throughput and peak RSS from /usr/bin/time;
# peak VRAM sampled with nvidia-smi for the CUDA runs. Every run's Kraken
# output is checked against upstream (sha256).
#
# Usage: bench.sh <upstream_kraken2> <kraken2-fast> <db> <reads_dir> <work> <threads> <reads...>
#   env DEVICES="cuda cpu" (default) chooses kraken2-fast modes; REPS=N (default 3)
#   env PAIRED=1 treats the reads list as R1 R2.
set -euo pipefail
UP=$1; FAST=$2; DB=$3; R=$4; W=$5; T=$6; shift 6
READS=(); for r in "$@"; do READS+=("$R/$r"); done
DEVICES=${DEVICES:-cuda cpu}; REPS=${REPS:-3}
PAIRFLAG=(); [[ ${PAIRED:-0} == 1 ]] && PAIRFLAG=(--paired)
mkdir -p "$W"
nseq=0

peak_vram() {  # pid -> sample used memory of this pid until it exits
  local pid=$1 out=$2 peak=0
  while kill -0 "$pid" 2>/dev/null; do
    local v
    v=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
        | awk -F', ' -v p="$pid" '$1==p{print $2}' | head -1)
    [[ -n $v && $v -gt $peak ]] && peak=$v
    sleep 0.2
  done
  echo "$peak" > "$out"
}

run() {  # label cmd...
  local label=$1; shift
  local best=""
  for rep in $(seq 1 "$REPS"); do
    local d="$W/$label.$rep"
    /usr/bin/time -f "%e %M" -o "$d.time" "$@" "${PAIRFLAG[@]}" "${READS[@]}" > "$d.out" 2> "$d.err" &
    local tp=$!
    local child=""
    if [[ $label == fast_cuda ]]; then
      for _ in 1 2 3 4 5 6 7 8 9 10; do child=$(pgrep -P "$tp" | head -1); [[ -n $child ]] && break; sleep 0.05; done
      [[ -n $child ]] && peak_vram "$child" "$d.vram" &
    fi
    wait "$tp"
    wait 2>/dev/null || true
    local wall rss proc
    read -r wall rss < "$d.time"
    proc=$(grep -oE "processed in [0-9.]+s" "$d.err" | grep -oE "[0-9.]+" || echo NA)
    nseq=$(grep -oE "^[0-9]+ sequences" "$d.err" | grep -oE "^[0-9]+" || echo 0)
    local vram=NA; [[ -s $d.vram ]] && vram=$(cat "$d.vram")
    local sha; sha=$(sha256sum < "$d.out" | cut -c1-16)
    printf '%-10s rep=%d wall=%ss classify=%ss rss=%sKB vram=%sMiB out_sha=%s\n' "$label" "$rep" "$wall" "$proc" "$rss" "$vram" "$sha"
    rm -f "$d.out"
  done
}

echo "# bench host=$(hostname) threads=$T db=$DB reads=${READS[*]} $(date -Is)"
run upstream "$UP" --db "$DB" --threads "$T"
for dev in $DEVICES; do
  run "fast_$dev" "$FAST" --db "$DB" --threads "$T" --device "$dev"
done
echo "# sequences=$nseq"
