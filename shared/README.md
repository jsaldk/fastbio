# Experimental decimal output

The optional Cargo feature `blood-backport` routes twelve unsigned output helpers in eleven tools through [packed_decimal.rs](packed_decimal.rs). The default path is unchanged. The feature needs a full checkout so the crate can include the shared Rust source. It adds no dependency on Blood. Keep the [MIT notice](BLOOD-LICENSE.txt) with the source.

To check the feature in a crate, run from the repository root with its manifest.

```sh
manifest=tools/bowtie2-fast/Cargo.toml
cargo check --manifest-path "$manifest"
cargo test --manifest-path "$manifest" --features blood-backport packed_
cargo build --manifest-path "$manifest" --features blood-backport --release
```

The tests cover the original wrapper signatures, existing buffer contents, decimal boundaries and the largest value of each type. The shared implementation is also tested against Rust Display. Verify that the tests run in the correct target. Some helpers live in library targets.

The two isolated trials at 262b2dc used single-digit, short, long, boundary and mixed integers. Candidates needed a 5% median gain and a positive lower quartile gain on mixed inputs, a win against a two-digit Rust control and at most 5% median regression on each distribution. Mash failed the single-digit check. The separate ufasta experiment is in [#56](https://github.com/jsaldk/fastbio/pull/56).

These are formatter results. Before enabling any tool by default, compare its full command, representative inputs, small cases, errors and exact output against the original and the direct Rust control. Check allocations, memory use and binary size as well as elapsed time. The packed version can temporarily append up to eight bytes to write fewer digits.
