#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
exec python3 -B campaign.py "$1" --pin "$2"
