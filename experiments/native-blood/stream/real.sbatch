#!/usr/bin/env bash
#SBATCH --job-name=ufasta-1mb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --exclude=puma
set -euo pipefail
umask 077
nodes="$(hostname) ${SLURM_JOB_NODELIST:?} ${SLURM_JOB_PARTITION:?}"
if [[ $nodes == *[Pp][Uu][Mm][Aa]* ]]; then exit 2; fi
cd "${SLURM_SUBMIT_DIR:?}"
options=()
cycles=5
if [[ ${1:-} == --all ]]; then
    options=(--all --window --sample-rss)
    cycles=1
    shift
fi
: "${1:?Supply a stable plain FASTA file}"
export TMPDIR="${SLURM_TMPDIR:-/var/tmp}"
args=()
for f in "$@"; do args+=(--file "$f"); done
bash experiments/native-blood/stream/replay.sh --asm \
    "ufasta-${SLURM_JOB_ID:?}.json" "${options[@]}" --cycles "$cycles" "${args[@]}"
