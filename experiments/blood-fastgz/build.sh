set -eu
(cd inflate && blood check && blood lint && blood test && blood build -o ../unpack)
rustc -C opt-level=3 -C lto=fat -C codegen-units=1 -C panic=abort port.rs -o port
# Keep lockfile resolution and generated files in scratch.
src=$(mktemp -d)
trap 'rm -rf "$src"' EXIT
cp -R ../../tools/fastgz/{src,Cargo.toml,Cargo.lock} "$src/"
(cd "$src" && cargo test --release --offline && cargo build --release --offline)
cp "$src/target/release/fastgz" stock
