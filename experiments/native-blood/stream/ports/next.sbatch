#!/usr/bin/env bash
#SBATCH --job-name=fastbio-fasta-stream
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --exclude=puma
set -euo pipefail
umask 077
where="$(hostname) ${SLURM_JOB_NODELIST:?} ${SLURM_JOB_PARTITION:?}"
if [[ $where == *[Pp][Uu][Mm][Aa]* ]]; then exit 2; fi
cd "${SLURM_SUBMIT_DIR:?}"
export TMPDIR="${SLURM_TMPDIR:-/var/tmp}"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
p=experiments/native-blood/stream/ports
python3 -B "$p/build.py" "$tmp/bin" --next
python3 -B "$p/bench.py" "$tmp/bin" --swiss "${1:?plain Swiss-Prot}" \
    --seqkit "${2:?seqkit-fast}" --seqtk "${3:?seqtk-fast}" --cycles "${CYCLES:-1}" \
    --output "fasta-${SLURM_JOB_ID:?}.json"
