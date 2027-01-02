# Experimental optimization strategy with Blood

[Command checks](confirmation.tsv) · [All 127 text probes](text/screen.tsv) · [Unsigned integer helpers](decimal/README.md)

Use Blood to try another implementation of a measured bottleneck, then carry useful changes back to Rust by hand. Keep an independently optimized Rust control. The default builds need no Blood toolchain. This directory contains experiments for a pinned revision and is outside the release build.

## How to try it on another command

1. **Pick the workload first.** Record revision, hardware, flags, input sizes, input hashes, thread counts, expected outputs and a regression budget. Profile the command on both common and difficult inputs. Reserve a separate workload for confirmation.
2. **Freeze a known-good reference.** Retain output order, bytes, diagnostics, exit status, memory constraints and fallback behavior. Include tiny and empty inputs, malformed records, boundaries and interrupted I/O when relevant. Independently validate the reference where possible.
3. **Isolate one change.** Compare current Rust, a direct Rust optimization and a Blood prototype. If practical, include the literal port separately. Transfer the algorithm or allocation pattern back to Rust behind a disabled-by-default feature. Keep the license with any adapted code.
4. **Test equivalence before timing.** Use a common oracle and full byte comparisons. Keep the cost of foreign calls visible. A native prototype with a different I/O boundary can establish correctness and suggest changes, but cannot provide a comparable command speedup.
5. **Compare the entire command.** Pin the same resources, use release builds, warm up, interleave pairs, keep outliers and repeat on a different input order. Report paired medians, wins, peak memory and executable size. Use several input shapes. A faster isolated loop can have a negligible impact elsewhere.
6. **Keep the simplest qualified implementation.** Investigate any regression. A useful screening rule is at least 1.05× median against stock, wins in both timing orders and at least three quarters of pairs. Compare directly with the Rust control before choosing the more complex design. Recheck on held-out workloads and a second host before considering a default change. Each tool needs its own decision.

## Trials

These are CPU experiments on a shared Linux host with an AMD EPYC 9V74. All CLI speedups below are for the specified inputs. The individual write-ups include the controls and limitations.

- [SeqKit natural sort](seqkit/README.md) · [#59](https://github.com/jsaldk/fastbio/pull/59). Caching a prefix rank cut repeated comparisons. In a separate 12-pair test of the feature, the combined Rust version reached 4.99× on 100,000 long shared-prefix identifiers and 1.71× on 94,760 repeated fixture headers with synthetic payloads. The direct comparator reached 2.36× and 1.19×. The combined change scored 4.96× and 1.76× on repeat. Presorted input ranged from 0.96× to 1.06× across those runs. All 268 command cases agreed byte for byte. An independent ordering oracle checked 80.
- [ufasta sizes](ufasta/README.md) · [#56](https://github.com/jsaldk/fastbio/pull/56). The packed formatter reached 1.28× on short records in the original 30 rounds. Longer records diluted the gain. The 12-pair check favored the direct control for medium records and found no clear winner for long ones.
- [fastgz input](fastgz/README.md) · [#57](https://github.com/jsaldk/fastbio/pull/57). Reusing initialized memory gave 1.66× on repetitive text from an 8 KiB pipe at the default block size. The direct control achieved 1.70×. Regular files showed little change.
- [Catalog discovery](launcher/README.md) · [#58](https://github.com/jsaldk/fastbio/pull/58). Reusing lookups gave 1.25–1.29× for listing a mock mixed installation. No underlying tool ran in this test.
- [Decimal screen](decimal/README.md) · [#60](https://github.com/jsaldk/fastbio/pull/60). Thirteen of 14 helpers passed twice, including ufasta. Twelve sites in 11 other tools have opt-in wiring. Whole-command benefits remain unmeasured there. [Mash](mash/README.md) failed the single-digit guard even after four follow-ups.
- [Catalog text screen](text/README.md). Two passes covered 116 Rust and 11 Python directories, including the 113 launcher entries. A generic trim rewrite typically lost time. The ten initial leads were cold paths or required further checks. No generic replacement is proposed.

## Reproduce

Use the experiment files from this branch and a separate, pristine source tree. The scripts need Linux, Python 3.10+ with assertions enabled and a recent Rust toolchain. The native prototypes here used [Blood 0.0.24](https://github.com/anomalyco/blood/releases/tag/v0.0.24) and Clang 19. See [versions](seqkit/versions.txt). Some replays use offline Cargo, so populate the locked dependencies beforehand. Use a fresh work directory for each experiment. Select CPUs allowed by the local scheduler.

```sh
tmp=$(mktemp -d)
export FASTBIO="$tmp/base"
git worktree add --detach "$FASTBIO" 262b2dca8e17850554d390925573c661264e8fc5
cd experiments/blood
python3 -B text/screen.py "$FASTBIO" "$tmp/inventory.json" --inventory-only
python3 -B decimal/test_screen.py
```

The inventory and regression checks above require only Python. Each trial directory has its own instructions. Generated patches are standalone comparisons against the pinned tree. Do not layer them over the feature branches.

### Optional command confirmation

Use the [paired runner from #51](https://github.com/jsaldk/fastbio/blob/0b28c70fb3df480c4a7a460aebcc3690c99e07e2/scripts/diagnostics/profile_trials.py) locally. This is a separate check that captures stdout to a temporary file and verifies its digest on every invocation. It does not check stderr. The individual experiments above use their own timers. The results can differ, especially for commands with large outputs.

Build the original and the feature for each of #56 and #59 in release mode. Place the binaries named ufasta-fast and seqkit-fast in separate default and candidate directories. Use the ufasta and SeqKit replay work directories after running their full benchmarks, including the second permutation in SeqKit. They supply the direct controls and inputs. Point the runner argument at the local copy of profile_trials.py.

```sh
python3 confirm.py /path/to/profile_trials.py /path/to/builds \
  /path/to/ufasta-work /path/to/seqkit-work "$tmp/check" --cpu 6
```

[First run](confirmation.tsv) · [Second run](confirmation-repeat.tsv). Each row summarizes 12 alternating pairs against its own baseline. Times are medians in milliseconds. Speedup is the median of within-pair ratios. The runner reports peak RSS in KiB. Keep the full JSON files local since they include paths and arguments. These repeat measurements reuse the hardware and inputs, so they cannot establish generality across datasets or hosts.
