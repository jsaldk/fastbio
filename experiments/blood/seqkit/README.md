# SeqKit natural ordering

[Source comparator](https://github.com/jsaldk/fastbio/blob/262b2dca8e17850554d390925573c661264e8fc5/tools/seqkit-fast/src/seq_util.rs#L304) · [Sort call sites](https://github.com/jsaldk/fastbio/blob/262b2dca8e17850554d390925573c661264e8fc5/tools/seqkit-fast/src/cmd/sort.rs#L482) · [Blood release](https://github.com/anomalyco/blood/releases/tag/v0.0.24)

## What ran

- **orig** is the original release command built with the included dependency lock.
- **bloodcmp** is a literal Blood rewrite of the natural comparator. The Rust host calls it through a shared library, with a trap check after each call. Call overhead is included. This does not measure a standalone Blood sort.
- **prefix** skips the common prefix at a token boundary. It uses the original Rust comparator on the remaining bytes and the same surrounding comparison scaffolding as the cached versions.
- **blood** computes one 64-bit rank per eligible item with a native Blood function, linked to the Rust CLI via the same foreign interface. The original Rust comparator resolves ties. This tests shifting work from each comparison to each record.
- **back** is the hand-written Rust version of that rank function. No foreign calls or additional dependency.
- **direct** is an independent Rust-only optimization. It skips common bytes eight at a time and examines the number at the first difference. Leading zeros, arbitrary-length numbers and mixed bytes retain the reference ordering.
- **combo** combines back and direct. If the first 64 adjacent pairs appear monotonic it omits the prepass. All items are still sorted with the exact comparator. This variant was developed after the first experiment, then measured in a second pass with a different shuffle.

## Why the keys work

A non-digit retains its byte value. A run of digits first ranks by its significant length, then by significant digits, then by its count of leading zeros. Length markers occupy the ASCII digit range so digit versus non-digit order stays intact. A second length byte represents lengths from 9 upward. Saturated lengths and zeros terminate the key immediately. Truncation to eight bytes or zero padding can create ties. Every tie falls back to the full ordering on the remaining suffix. The common prefix ends before any partial numeric run. The rank reuses the item's existing numeric field.

Caching applies to the 64-bit, memory-mapped natural ID or name sort for at least 2,048 records. Small, compressed, folded-line, two-pass, case-insensitive and streaming inputs can take other paths. The combined version also uses the direct comparator in those paths. The release executable size can be found in versions.txt.

## Replay

On Linux with four schedulable CPUs, use a pristine [FastBio checkout](https://github.com/jsaldk/fastbio) at 262b2dca8e17850554d390925573c661264e8fc5. Install the versions in versions.txt. The verified official Linux x86-64 Blood 0.0.24 archive had SHA-256 e17a873659d8efbc8b772a50fdfda5d4caa34918f03d69b7bbc519028aceda94. Running the full experiment requires Blood and Clang 16 or newer. Cargo needs its usual registry access or cached crates.

Run in this directory with Python assertions enabled.

```sh
export FASTBIO=/path/to/fastbio
export WORK=$(mktemp -d)
python3 build.py
python3 check.py
python3 edge.py
python3 bench.py
python3 build.py combo test
python3 edge.py combo
REPEAT=1 OUT=repeat.json MODES="orig direct back combo" python3 bench.py
python3 analyze.py "$WORK/results.json" "$WORK/repeat.json" > "$WORK/paired.json"
```

For a Rust-only trial, use a fresh WORK directory, run `python3 build.py orig direct back combo test`, then `python3 edge.py combo` and `REPEAT=1 OUT=repeat.json MODES="orig direct back combo" python3 bench.py`. The scripts write experimental binaries, regenerated patches, intermediate inputs and timings to WORK. Use a fresh WORK directory outside the checkout. The direct and combined patches contain the same direct comparator.

## Inputs and uncertainty

Each measured command runs `seqkit-fast sort -N -j THREADS FILE`. Timing begins before launching the program and ends after the process exits, with stdout sent to /dev/null. A separate complete stdout comparison runs before any timings. A shared Linux virtual host exposed an EPYC 9V74. Affinity was one CPU or four. Each input has one extra warm-up round followed by 11 rounds with a shuffled order. Some independent work ran on other cores. Warm cache and scheduler noise can affect results. No observations were removed. The paired speedup is the median of baseline time divided by candidate time in each round. It need not equal the ratio of separate median times. The 95% percentile bootstrap intervals resample paired rounds 10,000 times and describe only this host and input.

- **prefix** has a long common run label followed by an integer. **plain** uses id followed by an integer. **sorted** is presorted plain input.
- **random** uses scrambled hexadecimal identifiers. **multi** uses multiple varying numeric fields separated by punctuation. **collision** forces many equal cached ranks with 32 initial groups and long matching numeric substrings.
- **fixtures** uses 2,369 header occurrences from FastBio test files. The large case repeats them 40 times with distinct row metadata, giving 94,760 records. The small case uses them once. In both, payloads are synthetic. All timings use inert X payloads and the indicated unwrapped length.
- results.json covers the first six variants. repeat.json uses a second permutation for the Rust variants, adds combo and four further cases. The presorted input is unchanged. The two passes share hardware and data generators. Each within-pass comparison uses exactly the same input bytes. See bench.py for the fixed seeds.

## Correctness

check.py extracts the original comparator, compiles parity.rs and checks every pair of 0–4-byte strings over an eight-byte alphabet, 500,000 deterministic mixed-byte pairs, and 2,704 boundary pairs including million-digit runs. This checks both language versions of the rank, the direct Rust and Blood comparators, and resolution of rank ties against the unmodified comparator. See parity.log.

edge.py checked all 268 command cases independently for each tested candidate against the original. The tests include repository fixtures, CRLF, missing final newlines, duplicates, zero padding, saturation, reverse, name, case, two-pass, alternate sort modes, FASTQ, gzip and the threshold. In 80 cases a separate Python oracle also verified ordering and stability. The combined patch passed two new Rust unit tests and the five existing integration tests. These checks cover the tested inputs. They do not prove equivalence for all possible data.
