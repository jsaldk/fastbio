# fastgz CLI property tests

Run from the repository root. All payloads are synthetic. The PR workflow uses
read-only permissions and pinned GitHub source commits. With the tools
installed the checks run locally without a service, dataset, or GPU.
The native CI job uses pinned GitHub commits with the same package versions
and dependency edges as the lockfile. It builds in a temporary directory.
Those sources are not a byte-for-byte verification of registry packages.
Use the cached locked commands below to check a local release build.

## CLI checks

- `python3 -B assurance/fastgz/properties.py --self-test` checks the GNU gzip
  reference, independent BGZF fixtures and eight fault controls. This does
  **not** exercise the fastgz binary.
- With locked dependencies available locally, test the full CLI and isolated
  source mutations. Unexpected build errors, hangs and panics are failures.

```sh
cargo test --manifest-path tools/fastgz/Cargo.toml --locked --offline -j 2
cargo build --manifest-path tools/fastgz/Cargo.toml --locked --offline --release -j 2
python3 -B assurance/fastgz/properties.py --fastgz tools/fastgz/target/release/fastgz --mutate-native
```

The native run also tests a BGZF prefix and an ordinary gzip tail. Check
both byte parity and exit status on a pipe and a named file at one and
four threads. The truncated and bad-CRC variants must exit with status 1,
even if the reader already emitted all plaintext. The native source mutants
are built separately and must pass a valid control before rejection counts.
