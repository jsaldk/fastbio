#!/usr/bin/env bash
# GitHub runner only. Cargo stays offline. Do not edit the checkout or a user cache.
set -euo pipefail
tmp=$(mktemp -d "${RUNNER_TEMP:?}/fastgz.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export CARGO_HOME="$tmp/cargo" CARGO_NET_OFFLINE=true
mkdir -p "$CARGO_HOME" "$tmp/tools" "$tmp/assurance"
cp -R tools/fastgz "$tmp/tools/"
cp -R assurance/fastgz "$tmp/assurance/"
cd "$tmp"

source_at() {
    local dir=$1 repo=$2 sha=$3
    git init -q "$dir"
    git -C "$dir" fetch --quiet --depth=1 --no-tags "https://github.com/$repo.git" "$sha"
    test "$(git -C "$dir" rev-parse FETCH_HEAD)" = "$sha"
    git -C "$dir" checkout -q --detach FETCH_HEAD
}

source_at cfg-if rust-lang/cfg-if 8b0a2b0fc1fa3b3741b9e72895f390cf499fe36f # v1.0.5
source_at crc32fast srijs/rust-crc32fast 1cc840080a9f59b95018683890a0bf870fb64526 # v1.5.6
source_at crossbeam-channel crossbeam-rs/crossbeam d35ffde18a76ae9667f602d8c0127ff89ac2e4d4 # crossbeam-channel-0.5.15
source_at crossbeam-utils crossbeam-rs/crossbeam 2920c984290229ab4e0ca0452ef09e48a82063f3 # crossbeam-utils-0.8.23
source_at flate2 rust-lang/flate2-rs cd06529164c5447958f309e649ffe6c9d6329865 # v1.1.11
source_at memchr BurntSushi/memchr 9a179612d1a534ccd33546b9b21b44cc4ab3dfa6 # 2.8.4
source_at zlib-rs trifectatechfoundation/zlib-rs ead6f425b038de4a274cc51efafa9a968c5cc6cd # v0.6.10

# crossbeam-channel points to a sibling crate. Use the locked utils release.
mv crossbeam-channel/crossbeam-utils crossbeam-channel/original-utils
mv crossbeam-utils/crossbeam-utils crossbeam-channel/crossbeam-utils
cat > "$CARGO_HOME/config.toml" <<CONFIG
[patch.crates-io]
cfg-if = { path = "$tmp/cfg-if" }
crc32fast = { path = "$tmp/crc32fast" }
crossbeam-channel = { path = "$tmp/crossbeam-channel/crossbeam-channel" }
flate2 = { path = "$tmp/flate2" }
memchr = { path = "$tmp/memchr" }
zlib-rs = { path = "$tmp/zlib-rs/zlib-rs" }
CONFIG

# Source identifiers change for path dependencies. Reject any package/version
# drift or a new dependency edge before compiling, including transitive deps.
manifest=tools/fastgz/Cargo.toml
cp tools/fastgz/Cargo.lock original.lock
cargo generate-lockfile --offline --manifest-path "$manifest"
python3 - <<'PY'
import tomllib

def graph(path):
    with open(path, "rb") as f:
        packages = tomllib.load(f)["package"]
    return sorted((p["name"], p["version"], sorted(p.get("dependencies", []))) for p in packages)

if graph("original.lock") != graph("tools/fastgz/Cargo.lock"):
    raise SystemExit("dependency graph drift, review the pinned source commits")
PY
rustc --version
cargo test --manifest-path "$manifest" --offline --locked -- --test-threads=1
cargo build --manifest-path "$manifest" --offline --locked --release
python3 -B assurance/fastgz/properties.py --fastgz tools/fastgz/target/release/fastgz --mutate-native

# Timing on a shared runner is diagnostic. Output mismatches still fail.
if [[ -z "${BASE_SHA:-}" ]]; then exit 0; fi
[[ "$BASE_SHA" =~ ^[0-9a-f]{40}$ ]]
source_at base jsaldk/fastbio "$BASE_SHA"
if ! cmp -s original.lock base/tools/fastgz/Cargo.lock; then
    echo '::notice::Skipping timing comparison across different dependencies'
    exit 0
fi

build_release() {
    cp tools/fastgz/Cargo.lock "$1/Cargo.lock"
    cargo build --manifest-path "$1/Cargo.toml" --offline --locked --release
}

compare_readers() {
    local mode rc
    for mode in multi bgzf; do
        rc=0
        python3 -B assurance/fastgz/paired.py --mode "$mode" --threads 4 \
            --baseline "$1" --candidate "$2" > "$mode.json" || rc=$?
        cat "$mode.json"
        python3 - "$mode.json" "$rc" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    report = json.load(f)
if len(report["samples"]) != 12 or int(sys.argv[2]) != {"supported": 0, "withheld": 2, "control": 2}[report["verdict"]]:
    raise SystemExit("incomplete or inconsistent decoder comparison")
print("reader screen", {k: v for k, v in report.items() if k != "samples"})
PY
    done
}
build_release base/tools/fastgz
compare_readers base/tools/fastgz/target/release/fastgz tools/fastgz/target/release/fastgz

# One-time compatibility check for the parallel reader work on PR 30.
source_at staging jsaldk/fastbio 6357a8a54e2982ed41bced22f0b3ef1ee4102e19
cmp original.lock staging/tools/fastgz/Cargo.lock
build_release staging/tools/fastgz
cp staging/tools/fastgz/target/release/fastgz ./before-cas
PYTHONPATH=assurance/fastgz python3 -B - <<'PY'
import gzip, subprocess, pathlib
from properties import bgzf_block, EOF
f = pathlib.Path('mixed.gz')
f.write_bytes(bgzf_block(b'head') + EOF + gzip.compress(b'tail', mtime=0))
assert gzip.decompress(f.read_bytes()) == b'headtail'
for binary in ('./before-cas','tools/fastgz/target/release/fastgz'):
    for n in ('1','4'):
        for args in ([],[f]):
            r = subprocess.run([binary,'-dc','-p',n,*args],input=b'' if args else f.read_bytes(),capture_output=True,timeout=10)
            print('mixed fixture',binary,n,'file' if args else 'pipe',r.returncode,r.stdout,r.stderr)
PY
diff -U2 base/tools/fastgz/src/gzip.rs tools/fastgz/src/gzip.rs > delta || test "$?" = 1
patch --fuzz=0 staging/tools/fastgz/src/gzip.rs < delta
cp -R tools/fastgz/src/gzip staging/tools/fastgz/src/
build_release staging/tools/fastgz
compare_readers ./before-cas staging/tools/fastgz/target/release/fastgz
cp -R assurance staging/
cargo test --manifest-path staging/tools/fastgz/Cargo.toml --offline --locked -- --test-threads=1
python3 -B staging/assurance/fastgz/properties.py --fastgz staging/tools/fastgz/target/release/fastgz --mutate-native
