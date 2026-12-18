#!/usr/bin/env bash
# GPU evaluation job: stage inputs to node-local scratch, print device info,
# run the parity matrix with --device cuda, and benchmark upstream (CPU) vs
# kraken2-fast (CUDA and CPU) with matched thread counts.
#
# sbatch -p <partition> --gres=shard:<TYPE>:<N> -o /var/tmp/kraken2-fast/logs/%x_%j.out \
#        slurm_gpu_eval.sh <stage_dir> <mode: smoke|parity|bench> [threads] [db_subdir] [reads...]
set -euo pipefail
STAGE=${1:?stage}; MODE=${2:-smoke}; T=${3:-8}; DBSUB=${4:-testdb}; shift 4 || true
READS=("$@")
JOB=${SLURM_JOB_ID:-manual}
RES=$STAGE/results/${MODE}_${JOB}
mkdir -p "$RES"
exec > >(tee -a "$RES/job.log") 2>&1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONNOUSERSITE=1
W=/var/tmp/kraken2-fast/job_$JOB
mkdir -p "$W" /var/tmp/kraken2-fast/logs
trap 'rm -rf "$W"' EXIT
echo "host=$(hostname) job=$JOB mode=$MODE threads=$T db=$DBSUB cvd=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv,noheader || true
rsync -a "$STAGE/${DIST:-dist}/" "$W/dist/"
# DBs stay cached node-locally between jobs (multi-GB); everything else is per job
DBC=/var/tmp/kraken2-fast/dbcache/$DBSUB
mkdir -p "$DBC"
rsync -a --delete "$STAGE/$DBSUB/" "$DBC/"
ln -s "$DBC" "$W/db"
df -h /var/tmp | tail -1
rsync -a "$STAGE/upstream/" "$W/upstream/"
mkdir -p "$W/reads"
FAST=$W/dist/bin/kraken2-fast
# upstream kraken2 script: $UPSTREAM_KRAKEN2 if set, else the staged copy
UP=${UPSTREAM_KRAKEN2:-$W/upstream/kraken2}
echo "upstream=$UP"
"$FAST" --info --db "$W/db"

case $MODE in
smoke)
  rsync -a "$STAGE/reads/se_edge.fq" "$STAGE/reads/pe_edge_1.fq" "$STAGE/reads/pe_edge_2.fq" "$W/reads/"
  "$UP" --db "$W/db" --threads "$T" --report "$W/up.rep" "$W/reads/se_edge.fq" > "$W/up.out" 2> "$W/up.err"
  "$FAST" --db "$W/db" --threads "$T" --device cuda --report "$W/gpu.rep" "$W/reads/se_edge.fq" > "$W/gpu.out" 2> "$W/gpu.err"
  cat "$W/gpu.err"
  cmp "$W/up.out" "$W/gpu.out" && cmp "$W/up.rep" "$W/gpu.rep" && echo "SMOKE_SE_IDENTICAL"
  "$UP" --db "$W/db" --threads "$T" --paired "$W/reads/pe_edge_1.fq" "$W/reads/pe_edge_2.fq" > "$W/up2.out" 2> /dev/null
  "$FAST" --db "$W/db" --threads "$T" --device cuda --paired "$W/reads/pe_edge_1.fq" "$W/reads/pe_edge_2.fq" > "$W/gpu2.out" 2> /dev/null
  cmp "$W/up2.out" "$W/gpu2.out" && echo "SMOKE_PE_IDENTICAL"
  ;;
parity)
  rsync -a "$STAGE/reads/" "$W/reads/"
  bash "$STAGE/scripts/parity.sh" "$UP" "$FAST" "$W/db" "$W/reads" "$W/parity" cuda "$T" | tee "$RES/parity_cuda.txt"
  ;;
cu12)
  # CU13 == CU12 library parity on the edge cohorts
  rsync -a "$STAGE/reads/" "$W/reads/"
  for lib in libkraken2fast_cuda.so libkraken2fast_cuda_cu12.so; do
    KRAKEN2_FAST_CUDA_LIB=$W/dist/lib/$lib bash "$STAGE/scripts/parity.sh" "$UP" "$FAST" "$W/db" "$W/reads" "$W/parity_$lib" cuda "$T" \
      | tee "$RES/parity_$lib.txt" | tail -1
    KRAKEN2_FAST_CUDA_LIB=$W/dist/lib/$lib "$FAST" --db "$W/db" --device cuda --threads 2 "$W/reads/se_edge.fq" 2>&1 >/dev/null | grep kraken2-fast || true
  done
  ;;
fallback)
  # automatic GPU -> CPU fallback when the table does not fit (VRAM capped
  # below the table size), and CUDA_VISIBLE_DEVICES="" ; both must match upstream
  rsync -a "$STAGE/reads/se_edge.fq" "$W/reads/"
  "$UP" --db "$W/db" --threads "$T" --report "$W/up.rep" "$W/reads/se_edge.fq" > "$W/up.out" 2> /dev/null
  "$FAST" --db "$W/db" --threads "$T" --report "$W/gpu.rep" "$W/reads/se_edge.fq" > "$W/gpu.out" 2> "$W/gpu.err"
  KRAKEN2_FAST_GPU_MEM_LIMIT=0.25 "$FAST" --db "$W/db" --threads "$T" --report "$W/cap.rep" "$W/reads/se_edge.fq" > "$W/cap.out" 2> "$W/cap.err"
  CUDA_VISIBLE_DEVICES="" "$FAST" --db "$W/db" --threads "$T" --report "$W/hid.rep" "$W/reads/se_edge.fq" > "$W/hid.out" 2> "$W/hid.err"
  for v in gpu cap hid; do
    grep "kraken2-fast:" "$W/$v.err"
    if cmp -s "$W/up.out" "$W/$v.out" && cmp -s "$W/up.rep" "$W/$v.rep"; then echo "FALLBACK_$v IDENTICAL"; else echo "FALLBACK_$v DIFFERENT"; fi
  done | tee "$RES/fallback.txt"
  ;;
prof)
  # stage timers for the GPU and CPU engines; READS: plain file names (1 = SE, 2 = PE)
  for f in "${READS[@]}"; do rsync -a "$STAGE/reads/$f" "$W/reads/"; done
  rf=(); for f in "${READS[@]}"; do rf+=("$W/reads/$f"); done
  pe=(); [[ ${#rf[@]} == 2 ]] && pe=(--paired)
  IFS=, read -ra TL <<< "$T"
  for t in "${TL[@]}"; do
    for dev in cuda cpu; do
      for rep in 1 2; do
        echo "== dev=$dev threads=$t rep=$rep"
        /usr/bin/time -f "wall=%e rss=%MKB" env KRAKEN2_FAST_PROFILE=1 "$FAST" --db "$W/db" --device $dev --threads $t \
          "${pe[@]}" --output /dev/null "${rf[@]}" 2>&1 | grep -E "processed|profile|wall=|kraken2-fast:" | tee -a "$RES/prof.txt"
      done
    done
  done
  ;;
bench)
  # READS: "se:<file>" or "pe:<r1>,<r2>"; T: comma list of thread counts
  for spec in "${READS[@]}"; do
    kind=${spec%%:*}; files=${spec#*:}; IFS=, read -ra fl <<< "$files"
    for f in "${fl[@]}"; do rsync -a "$STAGE/reads/$f" "$W/reads/"; done
    IFS=, read -ra TL <<< "$T"
    for t in "${TL[@]}"; do
      PAIRED=$([[ $kind == pe ]] && echo 1 || echo 0) bash "$STAGE/scripts/bench.sh" "$UP" "$FAST" "$W/db" "$W/reads" "$W/bench" "$t" "${fl[@]}" \
        | tee -a "$RES/bench.txt"
    done
  done
  ;;
esac
echo "done $(date)"
