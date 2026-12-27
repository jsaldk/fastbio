# Handwritten x86-64 experiments

[Two command trials](run1.json) · [Repeat](run2.json) · [Fresh inputs](heldout.json) · [Similar Rust sort](seqkit/control.json)

The standalone commands use handwritten Linux x86-64 assembly, ELF entry points and kernel system calls. No C library, Rust runtime or external codec is linked into them. Build scripts assemble source and extract static catalog strings. The separate integrated trials keep the full Rust CLI and replace selected functions. None of these experiments changes a default build.

## Where the time went

Speedups for the **standalone** commands below use the optimized Rust feature as baseline. Above 1× favors assembly. The two values are paired medians from separate runs. Each input must pass byte comparison before timing.

| Command and input | First | Repeat |
|---|---:|---:|
| sizes, short records | 1.74× | 1.58× |
| sizes, medium | 1.45× | 1.44× |
| sizes, long | 1.33× | 1.16× |
| Natural sort, long shared prefix | 1.34× | 1.23× |
| Natural sort, multiple numeric fields | 1.79× | 1.76× |
| Natural sort, many rank collisions | 2.03× | 1.91× |
| Natural sort, repeated fixture headers | 1.09× | 0.98× |
| Natural sort, sorted | 1.03× | 1.06× |
| Natural sort, random IDs | 1.35× | 1.29× |
| Natural sort, plain IDs | 1.58× | 1.55× |
| Natural sort, small fixture set | 2.62× | 2.60× |
| Catalog list, mixed mock installation | 1.82× | 1.84× |

- **Natural sort.** The standalone command skips a common prefix at a numeric boundary, then builds 32-byte natural keys. It uses stable radix passes over the first eight bytes and stable merges for tied groups. Ties on all 32 bytes use the full comparator. Changing just the comparator and rank in #59 was close to neutral. Against a [Rust control](seqkit/control.rs) using similar radix passes, the standalone command won by 1.16–1.35× on the larger tuning inputs. The control uses Rust's stable sort within a group, different parsing and a buffered writer. This comparison still includes implementation differences.
- **Fresh inputs.** Four additional synthetic cases were generated after implementation. Assembly against #59 achieved 1.26× on ticket IDs, 1.40× on nearly sorted IDs and 0.98× on 32 repeating IDs. Against the Rust radix control those results were 1.05×, 1.44× and 1.11×. Wrapped size listing measured 1.40× against #56. These results caution against unconditional dispatch.
- **Size reporting.** The pure command fuses line scanning, counting and buffered output. Replacing only the formatter in #56 gained 1.03–1.07× on short records. [Decimal trials](decimal/README.md) include all 14 helpers and the assembly-linked builds of 11 additional tools. Mixed integer batches gained a median 1.36× over the packed Rust implementation.
- **Catalog.** The [launcher experiment](launcher/README.md) gains only 1.09–1.11× over #58 when integrated. The standalone command also avoids general launcher startup. None of these timings covers the underlying tools.
- **Compression.** The [fastgz reader](fastgz/README.md) scored 1.002× against #57 over 13 workloads. Compression still uses the original Rust codec. [Handwritten inflate](inflate/README.md) matched valid payloads but achieved only 0.628× the throughput of single-worker fastgz. Keep Rust for gzip.
- **Text.** The [catalog screen](text/README.md) checks assembly equivalents for 127 sites. It cannot establish application speed.

## Standalone commands

Use Linux x86-64, GNU as and ld, nm and Python 3.10+ with assertions enabled. Use a separate source tree at [262b2dc](https://github.com/jsaldk/fastbio/tree/262b2dca8e17850554d390925573c661264e8fc5) as BASE. The registry option is only needed for list-x86. Run here in a fresh directory for outputs.

```sh
BASE=/path/to/fastbio-at-262b2dc
tmp=$(mktemp -d)
python3 build.py "$tmp/asm" --registry "$BASE"
"$tmp/asm/sizes" -i records.fa
"$tmp/asm/natural-sort" records.fa
"$tmp/asm/list-x86" list --all
"$tmp/asm/inflate" text.gz
"$tmp/asm/copy" < text
```

**Supported input matters.** These programs are scoped experiments, with their own command names, arguments and limits. The file readers expect a single stable regular file. Do not truncate or replace mapped data while a process is reading it.

- `sizes [-H] [-i] FILE` corresponds to `ufasta-fast -j 1 sizes` with the same options on plain files. LF is excluded from counts. CR is retained in the body as in the original file path. No stdin, decompression or multi-file mode.
- `natural-sort FILE` corresponds to `seqkit-fast sort -N -j 1` for plain one-line records with the default ID parser, stable ties and width 60. Up to 1,048,576 records. Header including marker and unwrapped payload each fit u32. It reserves 96 MiB of virtual index space and touches it as needed. Folded records, other formats and other sort options are outside this command.
- These two programs reserve a 1 MiB output buffer. They reject unsupported shapes with status 64 and use 74 for unhandled I/O errors. The tested missing-file, broken-pipe and full-device cases return 1 with matching diagnostics. Exact diagnostic wording is not guaranteed for all output sizes or failures.
- `list-x86 list [--all]` and `ls` as its subcommand render the pinned registry only. The catalog depends on the executable location and environment. `copy` is a stdin-to-stdout probe. `inflate` only decodes, with 128 MiB input, 256 MiB combined output and 8,192 blocks maximum. It rejects malformed streams without streaming partial output. The original CLI has different error behavior.

## Reproduction and correctness

Use the [previous trials](../blood/README.md) for the controls and workload generators. PR56 is 94c892b05030081758675853a1fde265c4715126 and PR59 is 5b717bc7233bc7a7e68015cf6d08e47e677211a6. Point each variable to the corresponding checkout. Use separate working copies and the supplied seqkit/Cargo.lock for the pinned Cargo dependencies when absent. Set UWORK and SWORK to the ufasta and SeqKit replay work directories after generating the second permutation. CTRL contains default/ and candidate/ release binaries named ufasta-fast and seqkit-fast as in the [#61 confirmation](../blood/README.md). Integrated builds require cached dependencies. Choose available logical CPUs.

```sh
python3 build.py "$tmp/linked" --ufasta "$PR56" --seqkit "$PR59"
python3 check_keys.py "$BASE" "$tmp/linked"
python3 check_commands.py "$tmp/linked/sizes" "$tmp/linked/natural-sort" \
  "$CTRL/default/ufasta-fast" "$CTRL/default/seqkit-fast"
python3 bench.py "$tmp/linked" "$CTRL" "$SWORK/inputs" "$UWORK" "$tmp/a.json" --cpu 6
python3 bench.py "$tmp/linked" "$CTRL" "$SWORK/inputs" "$UWORK" "$tmp/b.json" --cpu 8 --seed 371358
python3 seqkit/control.py "$tmp/linked" "$SWORK/inputs" "$tmp/radix.json" --cpu 8
python3 holdout.py "$tmp/linked" "$CTRL" "$tmp/fresh.json" --cpu 6
```

Run the key checks with the original Rust comparator and the rank from #61. They covered 21,911,761 short pairs, 500,000 deterministic random pairs and 2,704 boundary pairs. The command suite matched 430 size cases, 82 sort cases and 10 errors, plus 10 scope checks. It also passed against the integrated versions. The full SeqKit CLI with assembly passed the earlier 268 command cases, including 80 checked by a separate ordering oracle. Use the earlier edge.py with FASTBIO set to BASE and WORK/bin containing the default and integrated executables as orig and asm, respectively.

The host was a shared AMD EPYC 9V74, Linux x86-64, GNU binutils 2.44 and Rust 1.101.0. The main command trials use two warmups and 11 shuffled rounds per input on one logical CPU. Timings include process startup, warm input files and output to the null device. A separate exact output pass precedes the timed samples. In the ordering arrays, 0 is stock, 1 the earlier optimized Rust branch, 2 the integrated version and 3 the assembly command. The Rust radix control uses 15 paired rounds. Ranges reflect this host and these fixtures only. There are no production or GPU measurements.
