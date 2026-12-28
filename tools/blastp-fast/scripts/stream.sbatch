#!/usr/bin/env bash
#SBATCH --job-name=blastp-stream
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --exclude=puma
set -euo pipefail
umask 077
where="$(hostname) ${SLURM_JOB_NODELIST:-} ${SLURM_JOB_PARTITION:-}"
if [[ ${where,,} == *puma* ]]; then exit 2; fi
cd "${SLURM_SUBMIT_DIR:-$PWD}"
stock=$(realpath -e -- "${1:?NCBI blastp 2.9.0 executable}")
db=$(realpath -m -- "${2:?single-volume Swiss-Prot DB prefix}")
queries=$(realpath -e -- "${3:?representative query FASTA}")
long=$(realpath -e -- "${4:?long query FASTA}")
report="$PWD/blastp-${SLURM_JOB_ID:-$$}.json"
tmp=$(mktemp -d "${SLURM_TMPDIR:-/var/tmp}/blastp-stream.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export CARGO_TARGET_DIR="$tmp/target" TMPDIR="$tmp"
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${SLURM_CPUS_PER_TASK:-${THREADS:-1}}"
unset BATCH_SIZE BLASTP_FAST_GROUP_RESIDUES BLASTP_FAST_NO_GROUPS BLASTP_FAST_VERBOSE
rev=$(git rev-parse HEAD)
git diff --quiet HEAD -- tools/blastp-fast || { echo "Use a clean checkout" >&2; exit 2; }
git archive 262b2dca8e17850554d390925573c661264e8fc5 tools/blastp-fast | tar -xf - -C "$tmp"
(cd "$tmp/tools/blastp-fast" && cargo build --release --offline --locked)
cp "$CARGO_TARGET_DIR/release/blastp-fast" "$tmp/main"
cd tools/blastp-fast
cargo test --locked --offline --lib --test io_format --features stream-avx2,stream-sequential
build_trial() {
    cargo build --release --offline --locked --features "$2"
    cp "$CARGO_TARGET_DIR/release/blastp-fast" "$tmp/$1"
}
build_trial rows stream-tabular
build_trial advice stream-sequential
build_trial asm stream-avx2
build_trial both stream-avx2,stream-sequential
python3 -B scripts/stream_bench.py "$tmp" "$stock" "$db" "$queries" "$long" "$report" "$rev"
