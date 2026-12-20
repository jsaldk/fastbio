#!/usr/bin/env bash
# GPU evaluation job: copy a staged bundle to node-local scratch, print device
# info, check GPU == upstream parity (matched -t) and time GPU vs CPU modes.
# Usage (inside a Slurm GPU allocation):
#   gpu_eval.sh <stage_dir> <mode: smoke|bench> <threads> <ref_name> <reads...>
# <stage_dir> holds bin/ lib/ ref/ reads/ up/ ; results go to <stage_dir>/results/.
set -euo pipefail
STAGE=${1:?stage}; MODE=${2:?mode}; T=${3:?threads}; REF=${4:?ref}; shift 4
JOB=${SLURM_JOB_ID:-manual}
RES=$STAGE/results/${MODE}_${JOB}
mkdir -p "$RES"
exec > >(tee -a "$RES/job.log") 2>&1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
SCR=${SCRATCH_ROOT:-/var/tmp}/bwamem-fast/job_$JOB
mkdir -p "$SCR"
trap 'rm -rf "$SCR"' EXIT
echo "job=$JOB mode=$MODE threads=$T ref=$REF cvd=${CUDA_VISIBLE_DEVICES:-unset} cpus=$(nproc)"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv,noheader || true
lscpu | grep -m1 "Model name" || true
cp -r "$STAGE/bin" "$STAGE/lib" "$SCR/"
mkdir -p "$SCR/ref" "$SCR/reads"
cp "$STAGE/ref/$REF".* "$SCR/ref/"
for r in "$@"; do cp "$STAGE/reads/$r" "$SCR/reads/"; done
B=$SCR/bin/bwamem-fast
"$B" --info
cd "$SCR"
run() {  # tag device reads...
  local tag=$1 dev=$2; shift 2
  local files=(); for r in "$@"; do files+=("reads/$r"); done
  /usr/bin/time -f "$tag wall=%e user=%U sys=%S maxrss_kb=%M" "$B" mem -t "$T" --device "$dev" "ref/$REF" "${files[@]}" > "$tag.sam" 2> "$tag.err" || { tail "$tag.err"; return 1; }
  grep -E "wall=" "$tag.err"
  grep -E "M::gpu|E::" "$tag.err" | head -3 || true
}
UP=${UPSTREAM_BWA:-$STAGE/upstream/bwa}
runup() {  # tag reads...
  local tag=$1; shift
  local files=(); for r in "$@"; do files+=("reads/$r"); done
  /usr/bin/time -f "$tag wall=%e user=%U sys=%S maxrss_kb=%M" "$UP" mem -t "$T" "ref/$REF" "${files[@]}" > "$tag.sam" 2> "$tag.err" || { tail "$tag.err"; return 1; }
  grep -E "wall=" "$tag.err"
}
vram() {  # sample GPU memory of this job's device in the background; sets VPID
  local f=$SCR/vram.$1; : > "$f"
  # the sampler must not inherit our stdout (the tee pipe), or nothing downstream ever sees EOF
  ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES%%,*}" >> "$f" 2>/dev/null; sleep 0.5; done ) </dev/null >/dev/null 2>&1 &
  VPID=$!
}
# single-end on the first file, paired-end on the pair
base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES%%,*}" 2>/dev/null || echo 0)
echo "vram_baseline_mib=$base"
vram se; run gpu_se cuda "$1"; kill "$VPID" 2>/dev/null; echo "gpu_se vram_peak_mib=$(sort -n "$SCR/vram.se" | tail -1)"
BWAMEM_FAST_CUDA_LIB=$SCR/lib/libbwamemfast_cuda_cu12.so run gpu12_se cuda "$1"
run cpu_se cpu "$1"
[[ $MODE == bench ]] && runup up_se "$1"
if [[ $# -ge 2 ]]; then
  vram pe; run gpu_pe cuda "$1" "$2"; kill "$VPID" 2>/dev/null; echo "gpu_pe vram_peak_mib=$(sort -n "$SCR/vram.pe" | tail -1)"
  run cpu_pe cpu "$1" "$2"
  [[ $MODE == bench ]] && runup up_pe "$1" "$2"
fi
for m in se pe; do
  [[ -f gpu_$m.sam ]] || continue
  [[ -f gpu12_$m.sam ]] && echo "parity $m cu13-vs-cu12: $(diff <(grep -v '^@' gpu_$m.sam) <(grep -v '^@' gpu12_$m.sam) | grep -c '^[<>]') diff lines"
  echo "parity $m gpu-vs-cpu: $(diff <(grep -v '^@' gpu_$m.sam) <(grep -v '^@' cpu_$m.sam) | grep -c '^[<>]') diff lines"
  if [[ -f up_$m.sam ]]; then
    echo "parity $m gpu-vs-upstream(same node): $(diff <(grep -v '^@' up_$m.sam) <(grep -v '^@' gpu_$m.sam) | grep -c '^[<>]') diff lines"
  elif [[ -f $STAGE/up/${REF}_${m}_t$T.sam ]]; then
    echo "parity $m gpu-vs-upstream: $(diff <(grep -v '^@' "$STAGE/up/${REF}_${m}_t$T.sam") <(grep -v '^@' gpu_$m.sam) | grep -c '^[<>]') diff lines"
  fi
done
