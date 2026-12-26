# unizyme-fast

> **Original Tool:** [UniZyme](https://github.com/ZouJoelin/UniZyme) · **Original Authors:** UniZyme Contributors (DSSP 2.0.4 port: Kabsch, Sander & Hekkelman)
> **Paper:** [UniZyme (GitHub)](https://github.com/ZouJoelin/UniZyme) · **Upstream License:** `MIT (+ DSSP 2.0.4 BSL-1.0)`
>
> *This accelerated implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

In-process UniZyme runner replacing Biopython/`mkdssp` subprocesses with GPU-batched DSSP 2.0.4 & coordinate features (`uz_gpufeat.py`), reusing the shared ProtT5-XL pipeline (`catapro-fast` native + FlexAttention fallback), and running batched PyG GraphOptima inference.

## Speed and Memory: Before vs After

Measured on representative enzyme panels (100–300 sequences, mean ~441–444 aa) with strict parity against the unmodified upstream reference.

| Mode | Speedup | Time (Before → After) | Memory / VRAM (Before → After) | Parity |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** (NVIDIA L4, native `catapro-fast` ProtT5-XL, 25 PDBs) | **2.13×** vs Flex (`12.41 s` cached) | `32.39 s → 15.18 s` | `4.24 → 3.16 GiB` head (`3.67 GiB` embed) | `r ≥ 0.99999977`, `tm_max=0.013 °C` |
| **GPU** (NVIDIA L4, PyTorch FlexAttention, 30 PDBs) | **1.40×** vs SDPA | `27.17 s → 19.36 s` | `6.48 → 4.00 GiB` VRAM | `tm_max=0.0138 °C`, `pH/sol=0.0012` |
| **CPU** (`--cpu --threads 16`, EPYC 7452, 9 PDBs, mean 177 aa) | CPU DSSP/coord + native `catapro-fast` ProtT5 + GraphOptima GNN | `21.79 s` total (`7.06 s` feat + `7.29 s` ProtT5 + `1.03 s` GNN, `2.42 s/PDB`; `~4.0×` vs L4 on shorter PDBs) | `7.35 GiB` RSS (`0.00 GiB` VRAM) | `9/9` finite; native vs PyTorch CPU `pH≤6.8e-5`, `Tm≤1.3e-4` |

## Drop-In Usage

```bash
python3 tools/unizyme-fast/unizyme_run.py \
  --fasta enzymes.faa --unizyme /path/to/UniZyme \
  --structures ./structures --work ./work --out unizyme.tsv
```

## Requirements & Notes

Self-contained directory (bundles `uz_gpufeat.py` and `tmbed_run.py`). Requires `torch`, `torch_geometric`, and upstream UniZyme checkpoints.

### Optional diagnostics

Set `UZ_AUDIT=1` for hashes on stderr of features in input order, actual model
parameters and buffers (including values absent from the checkpoint), executed
batch boundaries, per-head outputs, final row order and structure confidence.
Use the [shared benchmark](../tmbed-fast/README.md#diagnose-prediction-differences)
with `--private-dir` to retain each process's stderr. Compare uncached repeats
first. Matching inputs and state with changing outputs point to the forward
pass. Hashing adds synchronization and time.

For a separate CLI diagnostic, set `UZ_DETERMINISTIC=1` and
`CUBLAS_WORKSPACE_CONFIG=:4096:8` before launch. PyTorch will raise for
known unsupported nondeterministic operations. Third-party kernels may still
vary. This does not seed omitted parameters or change the prediction gate.
