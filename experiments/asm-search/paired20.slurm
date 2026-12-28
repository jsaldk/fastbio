#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --job-name=asm-search20
set -euo pipefail

: "${SLURM_JOB_ID:?submit with sbatch}" "${SLURM_SUBMIT_DIR:?}" "${OUT:?}"
cd "$SLURM_SUBMIT_DIR"
case "${1:-}" in
  aa) q=${Q:?}; t=${FULL_SP:?}; stock=${MMSEQS:?}; fast=${MMSEQS_FAST:?}; extra=() ;;
  ss) q=${PDB:?}; t=${TARGETS:?}; stock=${FOLDSEEK:?}; fast=${FOLDSEEK_FAST:?}; extra=(--weights "${WEIGHTS:?}") ;;
  *) echo "supply aa or ss" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=""
threads=${SLURM_CPUS_PER_TASK:?}
export EXCLUDE_HOST=${RESERVED_HOST:?}
python3 -B -c 'from bench import allocation; import sys; print(allocation(int(sys.argv[1])))' "$threads"
dest="$OUT/$SLURM_JOB_ID-$1"
mkdir "$dest"
common=(--threads "$threads" --enhanced --pairs 4 --timeout "${COMMAND_TIMEOUT:-3600}")
case "${AA_PEAK:-0}" in
  0) ;;
  1) if [ "$1" = aa ]; then common+=(--peak); fi ;;
  *) echo "AA_PEAK must be 0 or 1" >&2; exit 2 ;;
esac
git rev-parse HEAD
status=0
python3 -B paired20.py "$1" stock "$q" "$t" "$stock" "$dest/stock" "${common[@]}" "${extra[@]}" || status=$?
python3 -B paired20.py "$1" fastbio "$q" "$t" "$fast" "$dest/fastbio" "${common[@]}" || status=$?
exit "$status"
