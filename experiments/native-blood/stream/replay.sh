#!/usr/bin/env bash
# Run in a checkout of #68 with the stream patch. No network or Slurm calls.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
top=$(git -C "$here" rev-parse --show-toplevel)
host="$(hostname) ${SLURM_JOB_NODELIST:-}"
if [[ $host == *[Pp][Uu][Mm][Aa]* ]]; then echo "Use a non-Puma host" >&2; exit 2; fi
if [[ $(uname -sm) != "Linux x86_64" ]]; then echo "Requires Linux x86-64" >&2; exit 2; fi
mode=full
if [[ ${1:-} == --asm ]]; then mode=asm; shift; fi
dst=$1
shift
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
bin="$tmp/bin"
mkdir "$bin"
rust() {
    local name=$1 ref=$2
    shift 2
    mkdir "$tmp/$name"
    git -C "$top" archive "$ref" tools/ufasta-fast | tar -xf - -C "$tmp/$name"
    (cd "$tmp/$name/tools/ufasta-fast"
     CARGO_TARGET_DIR="$tmp/$name/target" cargo build --release --locked --offline "$@")
    cp "$tmp/$name/target/release/ufasta-fast" "$bin/$name"
}
if [[ -n ${RUST_CONTROLS:-} ]]; then
    # Optional cached pair. Require the exact hashes from #68 run1.json.
    cp "$RUST_CONTROLS"/{stock,packed} "$bin/"
    (cd "$bin" && sha256sum -c - <<'HASHES'
aa1e5c7adaa0b79180a1e65b1aba892690c250504311abeb803874d36fbe6086  stock
6fcf9838d3055ea0139c8c041c8d8bb84ccae95d6ba08476b2312161a434b369  packed
HASHES
    )
else
    rust stock 262b2dca8e17850554d390925573c661264e8fc5
    if [[ $mode == full || ${1:-} == --all ]]; then
        rust packed 94c892b05030081758675853a1fde265c4715126 --features blood-backport
    fi
fi
if [[ -z ${ASM_SOURCE:-} ]]; then
    git -C "$top" archive 8c12c6693099531ad39d0b19b247ff2de7705fe5 experiments/x86_64 |
        tar -xf - -C "$tmp"
    ASM_SOURCE="$tmp/experiments/x86_64"
fi
(
    cd "$ASM_SOURCE"
    sha256sum -c - <<'HASHES'
004314ec74d6f4a8b7383170a48eb4eb3ece08998bce83b1cb38d9771b07bbc6  common/io.S
fcd088b2abdc029cc1d6d16bc652ee14be33f9c360951274ba0bf6ad3cd8773b  ufasta/sizes.S
a70ddbf821dd5b93277055b6339ace5e94e2fdee5aa066a1ac820dc25dec2485  decimal/decimal.S
HASHES
    as --64 common/io.S -o "$tmp/io.o"
    as --64 ufasta/sizes.S -o "$tmp/sizes.o"
    as --64 decimal/decimal.S -o "$tmp/decimal.o"
    ld -z noexecstack -o "$bin/asm" "$tmp/io.o" "$tmp/sizes.o" "$tmp/decimal.o"
)
cc -O2 -Wall -Wextra -Werror "$here/measure.c" -o "$bin/measure"
if [[ $mode == asm ]]; then
    as --64 "$here/stream.S" -o "$tmp/stream.o"
    as --64 --defsym BLOCK=37 "$here/stream.S" -o "$tmp/split37.o"
    ld -z noexecstack -o "$bin/stream-asm" "$tmp/stream.o" "$tmp/decimal.o"
    ld -z noexecstack -o "$bin/split37" "$tmp/split37.o" "$tmp/decimal.o"
    as --64 --defsym WINDOW=1 --defsym BLOCK=524288 "$here/stream.S" -o "$tmp/window.o"
    ld -z noexecstack -o "$bin/window" "$tmp/window.o" "$tmp/decimal.o"
    if [[ " $* " == *" --long128 "* ]]; then
        as --64 --defsym WINDOW=1 --defsym BLOCK=524288 --defsym LONG128=1 \
            "$here/stream.S" -o "$tmp/long128.o"
        ld -z noexecstack -o "$bin/long128" "$tmp/long128.o" "$tmp/decimal.o"
        python3 -B "$here/fuzz.py" "$bin/long128"
    fi
    if [[ " $* " == *" --stream-sweep "* ]]; then
        python3 -B "$here/stream_arms.py" "$bin" "$tmp/decimal.o"
    fi
    if [[ ${1:-} != --all ]]; then
        python3 -B "$here/qualify.py" "$bin" "$dst" "$@"
        exit 0
    fi
fi
export BLOOD_TOOLCHAIN=local BLOOD_CPU=x86-64-v3
export BLOOD_CLANG=${BLOOD_CLANG:-clang-18}
blood --version
if [[ $mode == asm && " $* " == *" --long128 "* ]]; then
    # Retain the pre-batching Blood executable as an independent control.
    git -C "$top" archive 314709ed76ca773d2fc84fd76f19c291d8a80aa4 \
        experiments/native-blood/stream/{main,package}.blood | tar -xf - -C "$tmp"
    (cd "$tmp/experiments/native-blood/stream"
     export HOME="$tmp" XDG_CACHE_HOME="$tmp/.cache"
     blood build --release -o "$bin/stream73")
fi
for name in sizes bounded stream; do
    mkdir "$tmp/$name-src"
    cp "$here/../$name/"*.blood "$tmp/$name-src/"
    (cd "$tmp/$name-src"
     export HOME="$tmp" XDG_CACHE_HOME="$tmp/.cache"
     blood test
     blood build --release -o "$bin/$name")
done
if [[ $mode == asm ]]; then
    if [[ " $* " == *" --long128 "* ]]; then
        python3 -B "$here/compare.py" "$bin" "$tmp/check.json" --check-only
    fi
    python3 -B "$here/qualify.py" "$bin" "$dst" "$@"
else
    python3 -B "$here/compare.py" "$bin" "$dst" "$@"
fi
