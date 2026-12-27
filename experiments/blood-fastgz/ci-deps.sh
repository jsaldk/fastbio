# Source only in a clean disposable GitHub runner. No registry access.
set -euo pipefail
vendor=$(mktemp -d)
get() {
    mkdir "$vendor/$1"
    curl -fsSL --retry 3 "https://github.com/$2/archive/$3.tar.gz" |
        tar xz -C "$vendor/$1" --strip-components=1
}
get zlib-rs trifectatechfoundation/zlib-rs ead6f425b038de4a274cc51efafa9a968c5cc6cd # v0.6.10
get flate2 rust-lang/flate2-rs cd06529164c5447958f309e649ffe6c9d6329865 # v1.1.11
get crc32fast srijs/rust-crc32fast 1cc840080a9f59b95018683890a0bf870fb64526 # v1.5.6
get memchr BurntSushi/memchr 9a179612d1a534ccd33546b9b21b44cc4ab3dfa6 # 2.8.4
get crossbeam-channel crossbeam-rs/crossbeam d35ffde18a76ae9667f602d8c0127ff89ac2e4d4 # crossbeam-channel-0.5.15
get crossbeam-utils crossbeam-rs/crossbeam 2920c984290229ab4e0ca0452ef09e48a82063f3 # crossbeam-utils-0.8.23
get cfg-if rust-lang/cfg-if 8b0a2b0fc1fa3b3741b9e72895f390cf499fe36f # v1.0.5
get libdeflate ebiggers/libdeflate 78051988f96dc8d8916310d8b24021f01bd9e102 # v1.23
# The upstream channel manifest uses a sibling path in the monorepo.
# Resolve it to the newer version actually specified by fastgz/Cargo.lock.
sed -i 's|path = "../crossbeam-utils", ||' "$vendor/crossbeam-channel/crossbeam-channel/Cargo.toml"
export CARGO_HOME="$vendor/cargo" CARGO_NET_OFFLINE=true
mkdir "$CARGO_HOME"
cat > "$CARGO_HOME/config.toml" <<CONFIG
[patch.crates-io]
zlib-rs = { path = "$vendor/zlib-rs/zlib-rs" }
flate2 = { path = "$vendor/flate2" }
crc32fast = { path = "$vendor/crc32fast" }
memchr = { path = "$vendor/memchr" }
crossbeam-channel = { path = "$vendor/crossbeam-channel/crossbeam-channel" }
crossbeam-utils = { path = "$vendor/crossbeam-utils/crossbeam-utils" }
cfg-if = { path = "$vendor/cfg-if" }
CONFIG

cmake -S "$vendor/libdeflate" -B "$vendor/build" -DLIBDEFLATE_BUILD_GZIP=OFF \
    -DLIBDEFLATE_BUILD_SHARED_LIB=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$vendor/build" -j2
export LIBRARY_PATH="$vendor/build"
