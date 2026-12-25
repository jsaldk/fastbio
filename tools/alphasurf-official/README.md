# Official AlphaSurf PINDER accelerator

Experimental opt-in adapter for the [authors' AlphaSurf](https://github.com/VictorGtn/AlphaSurf) by Victor Gertner, Frédéric Cazals and Vincent Mallet. Please cite [AlphaSurf](https://arxiv.org/abs/2612.37254). See [LICENSE](LICENSE). Bring your own trusted local checkout, native dependencies, model and input files. This is a preprocessing accelerator for the original Python CLI. It is outside the standalone FastBio binary distribution.

## What changes

The optional C++17 kernel finds components of triangles sharing any vertex, preserving first-face label order. Sparse vertex IDs take the SciPy path. The gradient kernel groups vertices by degree, keeps outgoing edges in order, and batches the same double-precision regularized solves and matrix products. Both substitutions are scoped to one invocation. The original radii, CGAL construction, wires, eigensolver, encoder weights, precision and outputs are preserved by design. Numerical equivalence must be checked on the actual deployment environment.

## Local checks

From this directory, set SRC to a clean upstream checkout and VERSION to early (059e556) or release (ef14a01). The full commit IDs and source SHA256s are in pins.json. The two-kernel check reads only the pinned Python functions and requires NumPy and SciPy. It uses a synthetic sphere, randomized tangent vectors and graphs with repeated edges. It reports CPU kernel times only.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
LIB="$(mktemp -d)/components.so"
c++ -O3 -std=c++17 -fPIC -shared components.cpp -o "$LIB"
python -m unittest -v
python verify_operators.py --repo "$SRC" --version "$VERSION" --native "$LIB"
```

Omit --native to use the portable SciPy component implementation. The unit tests build the C++ kernel in a temporary directory if a compiler is present.

## Matched H200 comparison

Install the upstream dependencies in the corresponding upstream environment. Use a single visible H200. Supply an independently verified digest for a trusted local checkpoint. The upstream loader can deserialize arbitrary Python objects. Never use an untrusted checkpoint, native library, source checkout or ESM cache.

```bash
python benchmark.py --version "$VERSION" --repo "$SRC" \
  --ckpt "$CHECKPOINT" --sha256 "$EXPECTED_SHA256" --pdb-dir "$PDB_DIR" \
  --native "$LIB" --out "$NEW_OUTPUT" --repeats 3 --batch-size 1
```

For the ESM-enabled wire checkpoint add these flags to the same command.

```bash
--require-wire-esm --esm-dir "$CACHE" --esm-manifest "$CACHE_MANIFEST"
```

Use a frozen manifest from cache generation. Include exactly one entry per input, keyed by PDB filename. Both fields are full lowercase SHA256 digests of the respective files. No ESM data is downloaded.

```json
{"sample.pdb": {"pdb": "<digest of sample.pdb>", "esm": "<digest of sample_esm.pt>"}}
```

The benchmark uses a single loaded model, one untimed pair then alternating reference and accelerated passes. It calls upstream embed.main with a single loader process. Only model loading and file writes are intercepted in both arms. The timer includes preprocessing, reading any cached ESM data, inference and copying outputs to host. It excludes model initialization, ESM production, tensor serialization, comparisons and pooling. CUDA synchronization brackets each pass. Use a bounded panel that fits two passes of CPU tensors in memory.

All four tensors per structure must match bit for bit against the initial official result, including each reference repeat, shape, dtype, ordered rows and coordinates. Any missing structure, nonfinite value, unused gradient path or mismatched call count fails the run. A failed reference repeat signals baseline variability. A zero component count means that kernel was unused. Results in report.json include input and checkpoint hashes, timings, peak allocated VRAM and invocation counts. Only successful comparisons export features.npz with IDs and the mean of the reference vertex embeddings (float64 accumulation, float32 storage). Use the same input directory and batch size across runs.

For normal embedding generation add --embed-only. This runs the accelerated upstream CLI once on its configured device and writes the native tensor files. This mode provides no parity or timing evidence. Always use a new output directory outside the upstream checkout.
