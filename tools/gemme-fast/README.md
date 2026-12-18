# gemme-fast

> **Original Tool:** [GEMME](http://www.lcqb.upmc.fr/GEMME/) (Global Epistasis Model for predicting Mutational Effects)  
> **Original Authors:** Elodie Laine, Yasaman Karami, Alessandra Carbone (LCQB, UMR 7238 CNRS, Sorbonne Université)  
> **Paper:** Laine E, Karami Y, Carbone A. *GEMME: A Simple and Fast Global Epistatic Model Predicting Mutational Effects*. *Molecular Biology and Evolution*, 2019;36(11):2604–2619. <https://doi.org/10.1093/molbev/msz179>  
> **Upstream License:** MIT License  
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

---

`gemme-fast` is a clean-room, zero-dependency pure Rust + runtime-dispatched AVX2 SIMD reimplementation of the GEMME prediction engine (`computePred.R` + `pred.R`), with a drop-in `gemme.py` wrapper preserving upstream CLI syntax.

## Performance & Parity (CPU)

Benchmarked head-to-head against unmodified upstream GEMME (`computePred.R` + `pred.R`) on identical FASTA MSAs and JET2 trace files (`*_jet.res`):

| Benchmark | Mode | Speedup | Wall Time (Before -> After) | Peak RAM (Before -> After) | Max Abs Error (Combi / Epi / Ind) |
| --- | --- | --- | --- | --- | --- |
| `aliBLAT.fasta` (14,783 seqs × 263 aa, full scan) | CPU (8t) | **~186x–419x** | `16.77s -> 0.04s–0.09s` | `366.5 MiB -> 6.0 MiB` (61x) | `5.33e-15 / 5.00e-16 / 5.33e-15` |
| `aliBLAT.fasta` (14,783 seqs × 263 aa, `-m` muts) | CPU (8t) | **~397x** | `11.92s -> 0.03s` | `360.0 MiB -> 6.0 MiB` (60x) | `3.55e-15 / 0.00e+00 / 4.00e-15` |
| `DYR_ECOLI` (5,000 seqs × 154 aa, full scan) | CPU (8t) | **~798x** | `7.98s -> 0.01s` | `129.5 MiB -> 3.0 MiB` (43x) | `5.33e-15 / 5.01e-16 / 5.33e-15` |

- `1t == 8t == taskset -c 0 -t 8`: **`0.000e+00`** (bit-exact across thread counts and CPU oversubscription).
- All 9 output tables (`normPred_evolCombi.txt`, `normPred_evolEpi.txt`, `normPred_evolInd.txt`, `pred_evolInd.txt`, `pred_evolEpi.txt`, `pssm.txt`, `pssm60.txt`, `pssm80.txt`, `conservation.txt`) match upstream `write.table` format and values to `<= 5e-14`.
- Note: When invoked without `--jet-res`, `gemme.py` delegates evolutionary-trace generation (`*_jet.res`) to upstream Java JET2 and runs the prediction stage natively through `gemme-fast`.

## Drop-In Usage

```bash
# Direct native CLI (with precomputed JET trace file)
gemme-fast --ali aliBLAT.fasta --jet-res BLAT_jet.res --prot BLAT -t 8

# Drop-in gemme.py wrapper (identical upstream CLI syntax)
python3 gemme.py aliBLAT.fasta -r input -f aliBLAT.fasta

# Drop-in gemme.py wrapper skipping Java JET when trace file is already computed
python3 gemme.py aliBLAT.fasta --jet-res BLAT_jet.res -t 8

# Selected single/multi-mutations mode
gemme-fast --ali aliBLAT.fasta --jet-res BLAT_jet.res -m mutations.txt -t 8
```

## Requirements & Build

Zero external crates; links only `libc`, `libm`, and `libgcc_s`.

```bash
cargo build --release
cargo test --release
```
