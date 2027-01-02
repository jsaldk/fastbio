#!/usr/bin/env bash
# One scheduler allocation. The absolute scripts directory survives batch spooling.
set -euo pipefail
if (( $# < 10 || $# > 11 )); then
    echo "usage: run.sh SCRIPTS OUT THREADS UPSTREAM STOCK PR55 TRAIN TARGET SEARCH_Q LINEAR_Q [CANDIDATE]" >&2
    exit 2
fi
scripts=$1 out=$2 threads=$3 src=$4 stock=$5 pr55=$6 train=$7 target=$8 search_q=$9 linear_q=${10}
candidate=${11-}
for path in "$@"; do
    [[ "$path" == "$threads" || "$path" == /* ]] || { echo "Use absolute paths" >&2; exit 2; }
done
EXCLUDE_HOST=${EXCLUDE_HOST:-}
[[ -n ${EXCLUDE_HOST//[[:space:]]/} ]] || { echo "Set EXCLUDE_HOST to the reserved host name" >&2; exit 2; }
mkdir "$out"
python3 "$scripts/allocation.py" --expect "$threads" --out "$out/allocation.json"
cat "$out/allocation.json"
export OMP_NUM_THREADS="$threads" OMP_DYNAMIC=FALSE CUDA_VISIBLE_DEVICES="" LC_ALL=C
unset RUNNER MMSEQS_NUM_THREADS FASTBIO_LINSEARCH_STOCK
jobs=$((threads < 8 ? threads : 8))
[[ $(git -C "$pr55" rev-parse HEAD) == bba6101bad902592d6f0c2ab4fe7b2be421fb232 ]]
echo "b7ef6e0e33df5dd4fa9cf988cbd8b4988c11a3a1255d2c377f13e1bb40c157fb  $stock" | sha256sum --check -
[[ $("$stock" version) == 8cc5ce367b5638c4306c2d7cfc652dd099a4643f ]]
# The full replay needs the same snapshot and query counts as the recorded reference.
python3 "$scripts/preflight.py" "$target" "$train" "$search_q" "$linear_q" "$out/inputs.json"
build_rust() {
    local srcdir=$1 dest=$2
    [[ -z $(git -C "$srcdir" status --porcelain -- tools/mmseqs-fast) ]] || {
        echo "Rust checkout must be clean: $srcdir" >&2
        return 2
    }
    git -C "$srcdir" rev-parse HEAD > "$dest.commit"
    cargo build --manifest-path "$srcdir/tools/mmseqs-fast/Cargo.toml" --locked --offline \
        --release --jobs "$jobs" --target-dir "$dest"
}
build_rust "$pr55" "$out/rust55"
arms=(--stock "$stock" --rust55 "$out/rust55/release/mmseqs-fast")
if [[ -n "$candidate" ]]; then
    build_rust "$candidate" "$out/candidate"
    arms+=(--candidate "$out/candidate/release/mmseqs-fast")
fi
for cc in gcc clang; do
    python3 "$scripts/build.py" --src "$src" --out "$out/$cc" --compiler "$cc" \
        --threads "$threads" --jobs "$jobs" --target "$target" --train "$train" \
        --evaluation "$search_q" --evaluation "$linear_q"
    arms+=("--$cc" "$out/$cc/mmseqs")
done
status=0
for workflow in easy-search easy-linsearch; do
    q=$search_q
    if [[ $workflow == easy-linsearch ]]; then q=$linear_q; fi
    rc=0
    python3 "$scripts/compare.py" "${arms[@]}" --threads "$threads" --rounds 6 --serial-check \
        --workflow "$workflow" --target "$target" --queries "$q" --out "$out/$workflow" || rc=$?
    if (( rc == 3 )); then status=3; elif (( rc != 0 )); then exit "$rc"; fi
done
# Detect any input changes between training and the two independent replays.
python3 "$scripts/preflight.py" "$target" "$train" "$search_q" "$linear_q" "$out/inputs-after.json"
cmp "$out/inputs.json" "$out/inputs-after.json"
exit "$status"
