# Exact cuBLASLt encoder experiments

The normal Cargo and CUDA builds are unchanged. The optional helper compiles with
`FASTBIO_EXACT_TUNE` and an external C++17 `exact_tune.cuh` supplied locally.
Use a trusted local header implementing the following interface.

```cpp
namespace exact_tune {
bool enabled();
bool select_lt(cublasLtHandle_t, cublasLtMatmulDesc_t,
               cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
               cublasLtMatrixLayout_t, const void *, const void *, void *,
               size_t output_bytes, void *workspace, size_t workspace_bytes,
               cudaStream_t, cublasLtMatmulAlgo_t& incumbent, const char *tag);
}
```

The runner requires an excluded host or partition substring before building.
Both arms also require the local header’s execution policy to accept the node.
The selector must benchmark 8 or 16 heuristics on scratch output and preserve
the incumbent unless a faster algorithm passes repeated byte checks. Return
false on a failed reference or device error. Emit one
`exact_tune tag=<tag> winner=<index>` line on stderr for each successful selection.

For each new bucket the normal algorithm is chosen first, including its existing
search on large buckets. Both arms use `CUDA_EXACT_TUNE=1`.
The control sets `FASTBIO_EXACT_CONTROL=1`. In the tuned arm one eager pass uses the live
first-layer inputs to calibrate each of the four plans before graph capture.
Only the bucket holds the selected algorithms. A second, independent check on
**every batch** compares the complete FP32 token output and any pooled output
against an eager reference using the original algorithms. A graph failure
rejects the requested graph run. Outputs are poisoned before replay.

Run from the repo root with local binaries, weights, a FASTA and a native CUDA
toolkit. Use fresh output directories and the GPU's native architecture.

```bash
python3 -B -m unittest discover -s scripts/cuda_exact
python3 scripts/cuda_exact/compare.py catapro --cli "$CATAPRO_BIN" \
  --input "$FASTA" --weights "$T5_WEIGHTS" --tune-dir "$CUDA_TUNE_DIR" \
  --arch sm_90 --exclude-node "${EXCLUDED_NODE:?}" --out "$OUT/catapro"
python3 scripts/cuda_exact/compare.py squidly --cli "$SQUIDLY_BIN" \
  --input "$FASTA" --weights "$ESM2_WEIGHTS" --tune-dir "$CUDA_TUNE_DIR" \
  --arch sm_90 --exclude-node "${EXCLUDED_NODE:?}" --out "$OUT/squidly"
```

Repeat with `--no-graphs` in different directories. Include enough sequences
to reuse buckets and exercise token counts on both sides of 1024. The runner
checks fresh control, tuned, tuned and control processes. It requires identical
output files and per-batch byte counts across runs. CUDA events measure encoder
execution only. Process wall times include model loading, calibration and
verification. Keep them separate from any production performance claim.

### Diagnose a rejection

Inspect an existing output directory without a GPU or a rerun.

```bash
python3 scripts/cuda_exact/diagnose.py "$OUT/squidly"
```

Pair 0/3 compares stock repeats and 1/2 compares tuned repeats. Missing old
plan logs are reported as unknown. Every differing file fails, including
metadata and signed zero. FP32 coordinates are zero-based. New runs finish
all four processes before rejecting file differences so stock variability
can be separated from tuned variability. See `comparison.json` for the
device, batch and plan comparisons and the first differing byte.

For a separate diagnostic add `--fixed-first` in a fresh directory. Each
process still runs the original selection, records its natural index and
uses heuristic zero as the incumbent for both arms. Reject unstable
heuristic zero or any output difference. This mode produces no speedup or
qualification result. A stable fixed diagnostic does not clear a normal
replay failure or establish its cause.

### Isolate WMMA entry naming and throughput hints

Use the same local `exact_tune.cuh`, input, weights and CUDA-enabled CLIs as
above, with CUDA 13.3+, PTX 9.3+, cuobjdump and a native SM80+ device.
A missing or old NVCC writes `unavailable.json` and exits nonzero before any
of the eight builds. The original Lt-only runner remains independent.

```bash
python3 -B scripts/cuda_exact/mma.py catapro --cli "$CATAPRO_BIN" \
  --input "$FASTA" --weights "$T5_WEIGHTS" --tune-dir "$CUDA_TUNE_DIR" \
  --arch sm_90 --exclude-node "${EXCLUDED_NODE:?}" --out "$OUT/catapro-mma"
python3 -B scripts/cuda_exact/mma.py squidly --cli "$SQUIDLY_BIN" \
  --input "$FASTA" --weights "$ESM2_WEIGHTS" --tune-dir "$CUDA_TUNE_DIR" \
  --arch sm_90 --exclude-node "${EXCLUDED_NODE:?}" --out "$OUT/squidly-mma"
```

For each ptxas level (O3 and O2), compare the original WMMA attention entry,
a `cutlass_` prefix only, [the experimental CUDA pragma](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-programming-guide/05-appendices/cpp-language-extensions.html#mma-throughput-pragma)
only, and both together. The prefix tests a compiler heuristic. No CUTLASS
implementation is linked. NVCC stays at O3. Inspect the retained PTX, native
instruction hashes, resource dumps and ptxas logs before interpreting times.
Each WMMA specialization must contain MMA and lower to HMMA. The checker
rejects misplaced or missing directives and unrelated SASS changes within
a level. The ptxas level applies to the whole module.

Start with a small real FASTA, for example four sequences of at most 180
residues each. Keep the packed count including special tokens at or below
768. Check `tokens` and `bucket` in the logs. Both encoders start a timed
Lt search at bucket 1024, which can pick different incumbents across
processes. Test larger inputs separately and retain any rejections.

Use the native SM spelling, including `sm_90a` where appropriate. Each
build targets one cubin and checks its retained PTX target. Each batch
must issue one WMMA attention launch per encoder layer, counted on the
host during graph capture or eager dispatch. A graph receipt requires
successful replay. The eager reference is counted separately. The node
exclusion argument can add another exclusion to the built-in policy.

Use a new private directory per run. It retains 16 fresh process outputs
and full pre-trimming token and pooled bytes. Each level runs forward then
backward with the Lt selector disabled. `comparison.json` compares every
run to the first O3 control. Changes to device identity, batch byte counts,
Lt configurations, raw FP32 bytes or output files reject the matrix. Timings
are whole-encoder CUDA events with just two repeats per build. They do not
establish an isolated kernel speedup. Run `--fixed-first` separately to
diagnose natural Lt variability. It cannot qualify a result. Repeat with
`--no-graphs` or `--precision bf16` in fresh directories as appropriate.
