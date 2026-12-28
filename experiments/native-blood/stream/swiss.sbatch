#!/usr/bin/env bash
#SBATCH --job-name=ufasta-swiss
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --exclude=puma
set -euo pipefail
umask 077
where="$(hostname) ${SLURM_JOB_NODELIST:?} ${SLURM_JOB_PARTITION:?}"
if [[ $where == *[Pp][Uu][Mm][Aa]* ]]; then exit 2; fi
cd "${SLURM_SUBMIT_DIR:?}"
mode=${1:?warm or cold}
case "$mode" in warm|cold) ;; *) exit 2 ;; esac
source_file=$(realpath -e -- "${2:?plain full Swiss-Prot FASTA}")
export TMPDIR="${SLURM_TMPDIR:-/var/tmp}"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
extra=()
case "${3:-base}" in
    base) ;;
    sweep) extra=(--stream-sweep) ;;
    *) echo "third argument must be base or sweep" >&2; exit 2 ;;
esac
base="ufasta-${SLURM_JOB_ID:?}-$mode"
s=experiments/native-blood/stream
(cd "$s" && python3 -B -m unittest -v test_compare)
python3 -B "$s/swiss.py" "$source_file" "$tmp/views" > "$base-input.json"
bash "$s/replay.sh" --asm "$base.json" --all --window --long128 --sample-rss \
    "${extra[@]}" --cache "$mode" --cycles "${CYCLES:-1}" --file "$source_file" \
    --file "$tmp/views/long.fa" --file "$tmp/views/wrapped.fa"
python3 -B - "$base" <<'PY'
import json
import sys
from pathlib import Path
base = sys.argv[1]
data = json.loads(Path(base+'.json').read_bytes())
meta = json.loads(Path(base+'-input.json').read_bytes())
if len(data['results']) != 6 or data['results'][0]['input_sha256'] != meta['input_sha256']:
    raise SystemExit('input changed or incomplete matrix')
if data['results'][0]['input_sha256'] == data['results'][4]['input_sha256']:
    print('Wrapped file is identical to full input; count this as a repeat.')
PY
