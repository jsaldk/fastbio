#!/usr/bin/env bash
# Run from tools/foldseek-fast on one assigned AVX2 CPU node.
set -euo pipefail
if (( $# < 4 || $# > 5 )); then
    echo 'bash asm/replay.sh QUERY TARGET NEW_OUTPUT_DIR THREADS [STOCK_FOLDSEEK]' >&2
    exit 2
fi
q=$1
t=$2
out=$3
threads=$4
stock=${5:-}
[[ $threads =~ ^[1-9][0-9]*$ && $out == /* ]]
[[ ${SLURM_JOB_NUM_NODES:-1} == 1 && ${SLURM_NTASKS:-1} == 1 && ${NHOSTS:-1} == 1 ]]
[[ -z ${SLURM_CPUS_PER_TASK:-} || $SLURM_CPUS_PER_TASK == "$threads" ]]
[[ -z ${NSLOTS:-} || $NSLOTS == "$threads" ]]
if [[ -n ${PE_HOSTFILE:-} ]]; then
    awk -v n="$threads" 'NF>=2 {h[$1]=1; s+=$2} END {exit !(length(h)==1 && s==n)}' "$PE_HOSTFILE"
fi
if [[ -n $stock ]]; then [[ -x $stock && $stock == /* ]]; fi
mkdir "$out"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="$threads" LC_ALL=C FOLDSEEK_FAST_PROFILE=1
jobs=$((threads < 8 ? threads : 8))
{
    hostname
    git rev-parse HEAD
    printf 'threads=%s slurm=%s sge=%s\n' "$threads" "${SLURM_JOB_ID:-}" "${JOB_ID:-}"
    printf 'query=%q target=%q\n' "$q" "$t"
    rustc --version
    as --version
} > "$out/context.txt"

cargo test --locked --offline --features asm-3di --jobs "$jobs" --target-dir "$out/asm" \
    > "$out/tests.log" 2>&1
cargo build --release --locked --offline --jobs "$jobs" --target-dir "$out/native"
cargo build --release --locked --offline --jobs "$jobs" --target-dir "$out/asm" --features asm-3di
declare -A bins
bins[native]=$out/native/release/foldseek-fast
bins[asm]=$out/asm/release/foldseek-fast
if [[ -n $stock ]]; then bins[stock]=$stock; fi
sha256sum "${bins[@]}" > "$out/binaries.sha256"
printf 'mode\tround\tarm\twall_s\tmax_rss_kib\n' > "$out/times.tsv"
printf 'mode\tround\treference\tarm\tbytes\trows\n' > "$out/parity.tsv"
status=0
for mode in 0 1; do
    for round in 0 1 2 3 4; do
        dir=$out/$mode.$round
        mkdir "$dir"
        order=(native asm)
        if (( round % 2 == 0 )); then order=(asm native); fi
        if [[ -n $stock ]]; then order+=(stock); fi
        for arm in "${order[@]}"; do
            /usr/bin/time -ao "$out/times.tsv" -f "$mode\t$round\t$arm\t%e\t%M" \
                "${bins[$arm]}" easy-search "$q" "$t" "$dir/$arm.m8" "$dir/$arm.tmp" \
                --threads "$threads" --prefilter-mode "$mode" --gpu 0 \
                --format-output query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits \
                > "$dir/$arm.log" 2>&1
            [[ -s $dir/$arm.m8 ]] || { echo "Empty output $dir/$arm.m8" >&2; exit 2; }
        done
        grep -q 'CPU 3Di .*backend: asm-' "$dir/asm.log"
        for arm in "${order[@]}"; do
            sort -T "$dir" "$dir/$arm.m8" > "$dir/$arm.sorted"
        done
        for ref in native stock; do
            [[ -f $dir/$ref.m8 ]] || continue
            bytes=0
            rows=0
            if cmp -s "$dir/$ref.m8" "$dir/asm.m8"; then bytes=1; else status=3; fi
            if cmp -s "$dir/$ref.sorted" "$dir/asm.sorted"; then rows=1; else status=3; fi
            printf '%s\t%s\t%s\tasm\t%s\t%s\n' "$mode" "$round" "$ref" "$bytes" "$rows" >> "$out/parity.tsv"
        done
        if ! cmp -s "$out/$mode.0/native.m8" "$dir/asm.m8"; then
            echo "Fixed native output differs in mode $mode round $round" >&2
            status=3
        fi
    done
done
exit "$status"
