# HomFam CPU comparisons

Use the [fast-mafft v10 panel](https://github.com/yih0nk/fast-mafft/blob/3d962cfc472dea20911c4125571985431954e4e4/bench/DATA.md). Reproduce the pinned comparison in [the workflow](../../.github/workflows/homfam-fft.yml). The 3,000-sequence SDR subset is a smoke test. Use P450, Acetyltransf, SDR and RVP in full, plus the first 20,000 and 20,001 complete records of the same P450 file for the threading boundary. Keep exact input bytes. Provide enough RAM for the unmodified baseline, including both distance triangles. Run on a dedicated Linux CPU node with GNU time and Python 3.11 or later.

```sh
python3 experiments/homfam/compare.py mafft "$file" --threads 32 \
  stock="$stock/bin/mafft" v10="$fast/bin/mafft" current="$old/mafft-fast" \
  candidate="$new/mafft-fast" > results.jsonl
```

Append asm=PATH or blood=PATH only for complete CLI implementations. Run separate comparisons with 1, 16 and 32 assigned physical cores. Set the affinity mask before starting Python to choose physical cores on the intended NUMA node. Record host, source commits, compilers, flags, and hashes of any helpers invoked by a launcher alongside the JSON. The script hides CUDA, selects explicit FFT-NS-2, checks input immutability and uses isolated working directories.

For FAMSA, choose famsa with stock FAMSA 2.5.2 and matching candidates. For FastTree use fasttree with an identical frozen aligned FASTA for all implementations and double-precision serial FastTree as stock. Only the FastBio paths receive -threads for that comparison. Record scaling vs FastBio at the same core count separately from speedup over serial. Each tool has its own reference bytes.

The first round warms up and all rounds check raw bytes. Ordering reverses each round. Report median measured wall time from process launch through exit and maximum GNU time peak RSS in KiB. RSS is the largest process high-water mark including waited children, as in fast-mafft, not the concurrent sum of multiple resident processes. Measure a separate isolated cgroup peak when aggregate memory is required. A failed command, empty file, unstable repeat or changed byte disqualifies that implementation from paired speedups and produces a nonzero exit. Diagnostic timings for mismatches remain visible. Inspect the first differing offset before changing any output formatting.
