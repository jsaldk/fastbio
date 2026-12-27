set -eu
(cd files && blood check && blood lint && blood test &&
    blood build files.manifest.main -o ../manifest &&
    blood build files.audit.main -o ../audit)
rustc --edition=2021 -O -C lto=fat -C codegen-units=1 files.rs -o port-files
for tool in fastmanifest fastbio-audit; do
    (cd "../../tools/$tool" && cargo build --release --offline)
done
cp ../../tools/fastmanifest/target/release/fastmanifest stock-manifest
cp ../../tools/fastbio-audit/target/release/fastbio-audit stock-audit
