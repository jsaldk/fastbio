# tmbed-fast

> **Original Tool:** [TMbed](https://github.com/BernhoferM/TMbed) · **Original Authors:** Michael Bernhofer & Burkhard Rost (TU Munich)
> **Paper:** [BMC Bioinformatics 2022](https://doi.org/10.1186/s12859-022-04873-x) · **Upstream License:** `Apache-2.0`
>
> *This accelerated implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

Accelerated shared ProtT5-XL pipeline combining optional native `catapro-fast` ProtT5-XL embeddings, PyTorch `FlexAttention` 1D relative-position bias LUT fallback (`-6.82 GiB` VRAM), `10.8×` faster exact Viterbi decoding, and optional cross-tool FP16 embedding cache.

## Speed and Memory: Before vs After

Measured on representative enzyme panels (100–300 sequences, mean ~441–444 aa) with strict parity against the unmodified upstream reference.

| Mode | Speedup | Time (Before → After) | Memory / VRAM (Before → After) | Parity |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** (NVIDIA L4, native `catapro-fast` ProtT5-XL, 250 enzymes) | **3.0×** vs cold Flex | `74.21 s → ~24.5 s` cold (`13.40 s` cached head) | `9.24 → 3.67 GiB` embed (`1.33 GiB` head) | `250/250` exact |
| **GPU** (NVIDIA L4, PyTorch FlexAttention, 300 enzymes) | **1.49×** vs SDPA | `51.45 s → 34.52 s` | `11.12 → 4.30 GiB` VRAM | `300/300` exact |
| **CPU** (`--cpu --threads 16`, EPYC 7452, 20 enzymes, mean 411 aa) | Native `catapro-fast` CPU ProtT5 + 16t TMbed (`3.0×` faster than PyTorch CPU fallback) | `38.85 s` total (`33.13 s` embed + `0.16 s` head, `1.94 s/seq`; `19.8×` slower than L4 native) | `8.33 GiB` RSS (`0.00 GiB` VRAM) | `4/4` class & segment exact vs GPU ref & PyTorch CPU |

## Drop-In Usage

```bash
python3 tools/tmbed-fast/tmbed_run.py \
  --fasta enzymes.faa --model-dir /path/to/prot_t5_xl_half_uniref50-enc \
  --work ./work --out tmbed.tsv
# Set ENZO_PROTT5_CACHE_DIR to share FP16 embeddings with light-attention-fast & unizyme-fast
```

## Requirements & Notes

Requires `torch`, `tmbed`, `transformers` (for PyTorch fallback), and optionally `catapro-fast` from this repository (`CATAPRO_FAST_BIN`).

## Exact native cache (opt-in)

TMbed, Light Attention and UniZyme can share a complete native embedding request.
Set `ENZO_PROTT5_EXACT=1`, `ENZO_PROTT5_CACHE_DIR` (local disk with POSIX flock),
`CATAPRO_FAST_BIN`, `CATAPRO_WEIGHTS_DIR` (containing `prot_t5_xl_u50.t5enc`)
and `ENZO_PROTT5_EXACT_RUNTIME` (a fixed deployment identifier covering the CUDA
driver, libraries and numerical settings). Keep binaries and weights immutable
during a run. Change the runtime identifier whenever those settings change.

Each lookup hashes the full executable and weights, including on warm hits.
It also hashes the absolute `CATAPRO_CUDA_LIB` override and installed
`libcatapro_cuda.so`, `libcatapro_cuda_cu12.so` and `libcatapro_fast.so` files
beside the executable, one directory above, under the user installation's
`lib` directory and on `LD_LIBRARY_PATH`. Include other candidates (for example
a compiled-in CUDA build path) in the colon-separated `ENZO_PROTT5_EXACT_LIBS`
file list. Missing declared files fail the lookup. Pin and hash any remaining
loader dependencies into `ENZO_PROTT5_EXACT_RUNTIME` for both environments.
Discovery cannot identify every library selected by the system loader.

The key also includes GPU
type, precision, token budget and ordered, deduplicated encoder inputs. A change
in batch composition can affect rounding, so partial overlap gets a fresh forward
pass. Concurrent misses for one key share a writer. Reads check length, finiteness
and a digest over the key and tensor bytes. Exact mode requires native CUDA and
fails on encoder errors. Remove the opt-in flag to restore the usual cache.
Use a scratch directory with sufficient space and clean it up after all users exit.

For a comparison, set the three binary, weight and runtime variables above. Run
from the repository root with local paths, replacing the example paths below.
Run with the TMbed and Light Attention interpreter. Pass
`--unizyme-python /path/to/venv/bin/python` for a separate UniZyme installation.
The harness freezes one FASTA and checks every output against its ordered IDs.
It requires the complete TSV schema, finite numeric values and identical output
bytes per tool. Use unique IDs. To allow known exclusions, prepare a JSON file
before running and pass `--exclusions exclusions.json`. For example,
`{"unizyme":{"example_id":"missing structure"}}` excludes one row from UniZyme
only. Omitted tools have no exclusions. The tool names are `tmbed`, `light` and
`unizyme`. Every included tool must produce at least one result.

The timed runs separate uncached reference, cold population, cross-tool access
and self-replay. TMbed must populate the fresh cache. Light Attention must hit
that entry on its first cached invocation. UniZyme is optional and may miss on
its first call if structure filtering changes the batch. All self-replays must
hit. The report includes observed hits, misses, row and exclusion counts.

```bash
python tools/tmbed-fast/bench_exact_cache.py --scratch /var/tmp \
  --command '["tools/tmbed-fast/tmbed_run.py","--fasta","panel.fa","--model-dir","model"]' \
  --command '["tools/light-attention-fast/localisation_run.py","--fasta","panel.fa","--model-dir","model","--checkpoint","head.pt"]' \
  --command '["tools/unizyme-fast/unizyme_run.py","--fasta","panel.fa","--unizyme","uz","--structures","structures"]'
```

### Diagnose prediction differences

Each tool also runs twice without the cache in fresh processes. A mismatch on
`uncached_repeat` fails qualification even when both cached results agree.
Compare `vs_reference` with `vs_first_cached` for counts of label, numeric,
formatting and signed zero changes. Missing, additional, duplicate or reordered
IDs fail before numeric comparison. No numeric tolerance is used.

The harness sets `ENZO_PROTT5_AUDIT=1`. When the runners emit an audit,
`audit_equal` compares the ordered inputs, unordered inputs and embedding hashes
with the first uncached process. `vs_tmbed_audit` checks each tool's first
cached invocation against TMbed. Equal unordered inputs with different ordered
inputs explain a distinct batch key. Matching embeddings with unequal TSVs
narrow the investigation to downstream computation or serialization.

Use `--private-dir /private/path/new-run` to retain local TSVs and stderr in a
new owner-only directory. The default keeps no raw files after exit. Keep
these files private. Logs can contain input identifiers and paths.

For a separate diagnostic, rebuild the native CUDA companion with support for
`CATAPRO_DISABLE_AUTOTUNE` and rerun with `CATAPRO_DISABLE_AUTOTUNE=1` in a
new directory. This compares two runs with the same modified algorithm
selection. To qualify against the original baseline, also compare every
modified output with the original uncached TSV byte for byte. Agreement
within the diagnostic alone cannot establish that equivalence.
