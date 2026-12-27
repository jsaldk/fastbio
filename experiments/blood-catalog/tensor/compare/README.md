# Direct PTX against FastBio CUDA

This experiment compares the existing CUDA WMMA attention implementation
with a [direct PTX QK product](qk.cuh). It uses the two published CUDA
sources for CataPro and Squidly at [262b2dc](https://github.com/jsaldk/fastbio/commit/262b2dca8e17850554d390925573c661264e8fc5).
[Staging](stage.py) checks their Git blob IDs and builds private shared
libraries in temporary storage. The production files are untouched.

The candidate replaces the query × key-transpose operation in the real
attention block. Two `mma.sync` instructions cover each 16 × 16 quadrant
for each group of 16 features. The softmax, value product, projection,
model and host application stay the same. Both paths use Tensor Cores.
The [standalone tile](../README.md) is a separate device smoke test.

## Run on a real GPU

Use one approved non-Puma Slurm GPU allocation, matching local CLI builds,
staged model files, a representative real FASTA, nvcc, cuBLASLt,
nvidia-smi and Python 3.11+. Set SM to the actual numeric architecture,
such as 80 for A100, 89 for L4 or 90 for H100. Use absolute paths and an empty
private result directory. Use a private local TMPDIR with enough space
for the output tensors. No downloads or scheduler submission are performed
by the runner.

```bash
set -eu
umask 077
cd experiments/blood-catalog/tensor/compare
python3 -B test_pair.py -v
for mode in encoder attention; do
    flags=()
    if [ "$mode" = attention ]; then flags+=(--attention-only); fi
    for prec in fp16 bf16; do
        suffix="$SLURM_JOB_ID-$mode-$prec.json"
        python3 -B pair.py catapro "$CATAPRO_BIN" "$T5_WEIGHTS" "$REAL_FASTA" \
            --source "$DATASET_ID" --sm "$SM" --precision "$prec" "${flags[@]}" \
            > "$PRIVATE/catapro-$suffix"
        python3 -B pair.py squidly "$SQUIDLY_BIN" "$ESM2_WEIGHTS" "$REAL_FASTA" \
            --source "$DATASET_ID" --sm "$SM" --precision "$prec" "${flags[@]}" \
            > "$PRIVATE/squidly-$suffix"
    done
done
```

The two local models must match the respective CLI weight formats
(`.t5enc` and `.esm2`). Keep unsupported precisions and failures visible.
A fresh process runs each arm. The diagnostic build repeats the live
QK multiplication in both forms and traps on any differing FP32 bit,
including signed zero. This build is excluded from timings. Each timed
arm has an untimed preflight and six balanced measured pairs by default.
Use `--pairs 12` to double the sample count.

## Read the evidence

* **Encoder** measures the sum of stream event intervals around the model
  body, after input copies and before output copies. The original graph
  selection stays in place. Times can include first-use costs.
* **Attention** uses a separate build with eager dispatch in both arms
  and event pairs around each whole attention kernel. It sums the
  intervals across layers. This includes softmax and the value product.
  Compare arms within a single mode on the same GPU.
* **Parity** requires successful exits, matching stdout, the same files,
  modes and bytes, and exact SHA-256 matches of every returned FP32
  tensor and its shape. The trace records the real GPU UUID, precision,
  architecture, graph mode and batch dimensions. Missing traces or
  precision fallback fail the run. The two CLIs print timing telemetry
  on stderr. A differing stderr digest makes strict command parity false
  and suppresses the wall ratio. Never label device ratios as full CLI
  gains. Wall measurements include trace I/O.
* **Provenance** includes Slurm job, node, source, GPU inventory and hashes
  of inputs, weights, host binary and scratch libraries. Check Slurm
  accounting and record GPU memory independently. Keep real inputs,
  local paths and logs private.

CI checks the harness and compiles the three attention variants with
NVRTC on SM80, SM89 and SM90 for FP16 and BF16. GPU execution, profiling,
native library linking and real input parity require the allocated device.
