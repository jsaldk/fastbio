set -eu
(cd inflate && blood check && blood lint && blood test && blood build -o ../unpack && blood build unpack.native.main -o ../native)
rustc --edition=2021 -C opt-level=3 -C lto=fat -C codegen-units=1 -C panic=abort port.rs -o port
# Keep lockfile resolution and generated files in scratch.
src=$(mktemp -d)
trap 'rm -rf "$src"' EXIT
cp -R ../../tools/fastgz/{src,Cargo.toml,Cargo.lock} "$src/"
(cd "$src" && cargo test --release --offline && cargo build --release --offline)
cp "$src/target/release/fastgz" stock
(cd "$src" && cargo test --release --offline --features reuse-input &&
    cargo build --release --offline --features reuse-input)
cp "$src/target/release/fastgz" reused
cp codec.rs "$src/src/lib.rs"
cat >> "$src/Cargo.toml" <<'TOML'

[lib]
name = "rawcodec"
crate-type = ["staticlib"]
TOML
(cd "$src" && cargo build --release --offline --lib)
export LIBRARY_PATH="$src/target/release${LIBRARY_PATH:+:$LIBRARY_PATH}"
(cd encode && blood check && blood lint && blood build -o ../pack && blood build pack.native.main -o ../native-pack)
