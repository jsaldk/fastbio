# usalign-fast

> **Original tool:** US-align — universal structure alignment of proteins, nucleic acids, and macromolecular complexes
> **Original authors:** Chengxin Zhang, Morgan Shine, Anna Marie Pyle, and Yang Zhang
> **Paper:** C. Zhang, M. Shine, A. M. Pyle, Y. Zhang. *US-align: universal structure alignments of proteins, nucleic acids, and macromolecular complexes.* Nature Methods 19, 1109–1115 (2022). <https://doi.org/10.1038/s41592-022-01585-1>
> **Foundational algorithms:** TM-align (Zhang & Skolnick, *Nucleic Acids Res.* 2005), MM-align (Mukherjee & Zhang, *Nucleic Acids Res.* 2009), RNA-align (Gong, Zhang & Zhang, *Bioinformatics* 2019).
> **License:** MIT (`LICENSE`).
>
> This clean-room native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite US-align when publishing results!

`usalign-fast` is a clean-room, zero-dependency drop-in acceleration of **US-align** written in pure Rust (`std`-only, zero external crates) + C11 AVX-512/AVX2 SIMD + optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 GPU kernels.

## Highlights

- **Pure CPU by default (`--device cpu`, 0 MiB VRAM, zero CUDA init):** Runs immediately on any x86-64 Linux machine without touching CUDA or allocating GPU memory (`ldd` links only `libc`, `libm`, and `libgcc_s`).
- **Four major workflows in one binary:**
  1. **Protein monomer alignment (`-mm 0`, default):** PDB & mmCIF (plain and inline `.gz`, no `gunzip` fork), 3-state secondary structure, 5 initial alignments (gapless threading, SS DP, local superposition + SS DP, fragment gapless search, SS+distance polish), iterative Kabsch + SIMD NW DP, exact `d0(L)` and TM-scores (`TM1`, `TM2`, `-a T`, `-u`/`-L`, `-d`).
  2. **Multimer / oligomer complex alignment (`-mm 1`, `-ter 0|1`):** multi-chain PDB/mmCIF parsing, all-chain-pair TM-score matrix, **exact Kuhn-Munkres (Hungarian) linear sum assignment**, and iterative complex-level joint Kabsch superposition + chain-constrained SIMD DP refinement.
  3. **RNA / DNA alignment (`-mol RNA` or auto-detected `C3'` atoms):** extracts `C3'` backbones and applies the exact RNA `d0(L)` formula (`0.6 * sqrt(L - 0.5) - 2.5` for `L >= 30`, piecewise table `0.3–0.7` for `L < 30`).
  4. **High-throughput batch screening (`-dir`, `-dir1` + `-dir2`, `-outfmt 2`):** parses every structure once into flat SOA buffers and runs parallel multi-threaded CPU SIMD (`-t N`) or opt-in batched GPU (`--device gpu`) across all `M x N` pairs.
- **100% byte-exact determinism:** Strict IEEE-754 arithmetic (`-ffp-contract=off` on CPU, `--fmad=false -prec-div=true -prec-sqrt=true -ftz=false` on GPU) and a shared pure-IEEE double Kabsch eigensolver guarantee **bit-for-bit identical output** across `CPU 1t == CPU 16t == scalar == AVX2 == taskset -c 0 == fallback == GPU CU13 == GPU CU12` across NVIDIA L40, L4, A40, and RTX A5000.
- **Additional upstream modes:** `-mm 3` / `-cp` circular permutation, `-se` superposed alignment extraction, `-byresi` / `-TMscore 1|2|5` (`-seq`), `-i` / `-I` user alignments, `-m <matrix.txt>`, `-o <sup_prefix>`, `-outfmt 0|-1|1|2`, `-fast`, `-split`, `-het`, `-mirror`.

## Performance & Parity (CPU Default vs GPU Opt-In vs Stock US-align)

Benchmarked head-to-head against stock `USalign` (version 20220511) on public SCOPe globins (26 structures = 325 pairs), a 50-structure protein panel (1,225 pairs), a 100-structure protein panel (4,950 pairs), a 20-structure RNA panel (190 pairs, 35–92 nt), and real multi-chain complexes (`1tim.pdb.gz` vs `8tim.pdb.gz`, 2×247 = 494 residues, plus a 4-chain permuted heterotetramer).

### Pure CPU (Default: `--device cpu`, 0 MiB VRAM)

Measured on AMD EPYC 7452 (AVX2):

| Workload | Mode | Speedup | Time before -> after | Peak RAM before -> after | VRAM | Parity vs Stock US-align |
|---|---|---:|---|---:|---:|---|
| Monomer SCOPe 26x26 (325 pairs) | CPU 16t (default) | **74.5x** | 9.68 s -> 0.13 s | n/r -> 2.0 MB | 0 MiB | `r = 0.9994`, mean `|dTM| = 0.00056` |
| Monomer SCOPe 26x26 (325 pairs) | CPU 1t | **4.8x** | 9.68 s -> 2.02 s | n/r -> 3.0 MB | 0 MiB | byte-identical to 16t & GPU |
| Protein batch 50x50 (1,225 pairs) | CPU 16t (default) | **64.4x** | 36.06 s -> 0.56 s | n/r -> 2.0 MB | 0 MiB | `r = 0.9993`, mean `|dTM| = 0.00066` |
| Protein batch 50x50 (1,225 pairs) | CPU 1t | **4.8x** | 36.06 s -> 7.59 s | n/r -> 5.0 MB | 0 MiB | byte-identical to 16t & GPU |
| Protein batch 100x100 (4,950 pairs) | CPU 16t (default) | **75.7x** | 146.11 s -> 1.93 s | n/r -> 9.0 MB | 0 MiB | byte-identical to 1t & GPU |
| Protein batch 100x100 (4,950 pairs) | CPU 1t | **5.0x** | 146.11 s -> 29.48 s | n/r -> 14.0 MB | 0 MiB | byte-identical to 16t & GPU |
| RNA batch 20x20 (190 pairs, `-mol RNA`) | CPU 16t (default) | **46.0x** | 0.46 s -> 0.01 s | n/r -> 2.0 MB | 0 MiB | `r = 0.9987`, mean `|dTM2| = 0.00348` |
| Multimer `-mm 1 -ter 0` (`1tim` vs `8tim`) | CPU 1t (default) | **25.3x** | 1.01 s -> 0.04 s | 4.1 MB -> 2.0 MB | 0 MiB | exact chain map (`:1,A:1,B`), `|dTM| = 0.0000` |
| 4-chain permuted complex (`-mm 1 -ter 0`) | CPU 1t (default) | — | 0.05 s | 2.0 MB | 0 MiB | exact Hungarian recovery (`:1,C:1,A:1,D:1,B`), `|dTM| = 0.0000` |

### v0.2.0 CPU Optimizations (vs v0.1.0, 100% Byte-Exact)

Measured on AMD EPYC 7452 (AVX2), identical inputs and CLI flags, pure CPU default (`--device cpu`, 0 MiB VRAM):

- **Fused IEEE-754 SIMD rotation + distance + `1/(d^2*rc+1)` kernel (`usa_rot_dist_inv_avx2`/`avx512`)** replacing separate scalar rotate/score loops in `tmscore_search`, `get_initial_gapless`, and `get_initial_fgt` (unaligned loads/stores only, parallel `vdivps`, strict scalar accumulation order for bit-exact parity).
- **Tighter Kabsch & DP inner loops:** contiguous initial windows bypass `k_ali` indirection, `u3b_from_arrays` splits contiguous vs indexed loops with `restrict`, `G=2` register-resident DP tiling avoids AVX2 YMM spilling while hiding `vdivps` latency on AVX2/AVX-512, branchless gather mask for explicit DP, and faster 128-bit rolling memoization hash.
- **Lower memory & parse overhead:** skips formatting unused alignment strings on `-outfmt 2` TSV batch runs and avoids per-line chain-ID `String` allocations in the PDB parser.

| Workload | Threads | Speedup (v0.1.0 -> v0.2.0) | Time v0.1.0 -> v0.2.0 | Peak RAM v0.1.0 -> v0.2.0 | Parity vs v0.1.0 |
|---|---:|---:|---|---:|---|
| Protein batch 100x100 (4,950 pairs) | 1t | **1.27x** | 16.11 s -> 12.65 s | 15.0 MB -> 11.0 MB | byte-exact |
| Protein batch 100x100 (4,950 pairs) | 8t | **1.28x** | 2.05 s -> 1.60 s | 12.0 MB -> 8.0 MB | byte-exact |
| Protein batch 100x100 (4,950 pairs) | 16t | **1.29x** | 1.06 s -> 0.82 s | 11.0 MB -> 6.0 MB | byte-exact |
| Protein batch 50x50 (1,225 pairs) | 1t | **1.28x** | 3.85 s -> 3.00 s | 5.0 MB -> 4.0 MB | byte-exact |
| Protein batch 50x50 (1,225 pairs) | 16t | **1.30x** | 0.26 s -> 0.20 s | 2.0 MB -> 2.0 MB | byte-exact |
| mmCIF batch 16x16 (120 pairs) | 1t | **1.28x** | 0.41 s -> 0.32 s | 2.0 MB -> 2.0 MB | byte-exact |
| RNA batch 20x20 (190 pairs, `-mol RNA`) | 1t | **1.33x** | 0.20 s -> 0.15 s | 2.0 MB -> 2.0 MB | byte-exact |
| Multimer 4-chain (`-mm 1 -ter 0`) | 1t | **1.67x** | 0.05 s -> 0.03 s | 2.0 MB -> 2.0 MB | byte-exact |

### Opt-In GPU (`--device gpu` / `--gpu 1`, Dual CUDA 13 & CUDA 12 `dlopen`)

Measured via Slurm shards (`--gres=shard:X:8`, median of 3 runs; stock US-align has no GPU mode, so "before" is the stock single-core CPU baseline above). Every GPU run produced **100% byte-identical output** (`cmp` / `sha256sum`) to CPU across both `libusalign_fast_cuda.so` (CU13) and `libusalign_fast_cuda_cu12.so` (CU12):

| Workload | GPU Backend | Speedup | Time before -> after (CU12 / CU13) | Peak Host RAM | Parity vs CPU & CU12/CU13 |
|---|---|---:|---|---:|---|
| Protein batch 50x50 (1,225 pairs) | NVIDIA L40 (`sm_89`) | **25.8x–50.8x** | 36.06 s -> 1.40 s / 1.55 s (0.71 s best) | 167 MB | 100% byte-exact |
| Protein batch 100x100 (4,950 pairs) | NVIDIA L40 (`sm_89`) | **45.9x–56.0x** | 146.11 s -> 2.61 s / 3.18 s | 180 MB | 100% byte-exact |
| Protein batch 100x100 (4,950 pairs) | NVIDIA RTX A5000 (`sm_86`) | **34.5x–41.3x** | 146.11 s -> 3.54 s / 4.23 s | 184 MB | 100% byte-exact |
| Protein batch 100x100 (4,950 pairs) | NVIDIA A40 (`sm_86`) | **30.0x–31.8x** | 146.11 s -> 4.60 s / 4.87 s | 201 MB | 100% byte-exact |
| Protein batch 50x50 (1,225 pairs) | NVIDIA L4 (`sm_89`) | **17.3x–19.7x** | 36.06 s -> 2.15 s / 2.09 s (1.83 s best) | 168 MB | 100% byte-exact |

## Drop-In Usage

```sh
# Drop-in monomer protein alignment (pure CPU default, 0 MiB VRAM)
usalign-fast A.pdb B.pdb
usalign-fast A.cif.gz B.pdb.gz -outfmt 2 -m matrix.txt -o superposed

# Multimer / oligomer complex alignment (Hungarian chain mapping + joint refinement)
usalign-fast complex1.pdb.gz complex2.pdb.gz -mm 1 -ter 0

# RNA / DNA alignment (auto-detects C3' atoms, or force -mol RNA)
usalign-fast rna1.pdb rna2.pdb -mol RNA

# High-throughput batch screens (pure CPU multi-threaded by default)
usalign-fast -dir pdbs/ list.txt -outfmt 2 -t 16 > hits.tsv
usalign-fast -dir1 queries/ q.list -dir2 targets/ t.list -suffix .pdb.gz -outfmt 2 -t 16

# Opt-in GPU batch screening (requires libusalign_fast_cuda.so or _cu12.so in ../lib/)
usalign-fast -dir pdbs/ list.txt -outfmt 2 --device gpu

# Drop-in USalign wrapper (symlink-safe)
ln -s /path/to/usalign-fast/wrappers/USalign ~/bin/USalign
```

### Environment Variables

- `USALIGN_FAST_ISA=scalar|avx2|avx512` — force a specific CPU DP kernel (output is bit-identical across all three).
- `USALIGN_FAST_CUDA_LIB=/path/to/libusalign_fast_cuda.so` — override runtime `dlopen` path for the opt-in CUDA library.

## Requirements & Build

- **Runtime:** Linux x86-64. Default pure-CPU mode needs only `libc`, `libm`, `libgcc_s`. Opt-in GPU mode needs an NVIDIA driver supporting CUDA 12 or 13 (Turing `sm_75` through Blackwell `sm_120`, plus PTX JIT for future architectures).
- **Build CPU binary (zero crates, offline):**
  ```sh
  cargo build --release --offline
  ```
- **Build dual CUDA 13 & CUDA 12 shared libraries:**
  ```sh
  scripts/build_cuda.sh dist/lib /usr/local/cuda-13 /usr/local/cuda-12
  ```
- **Run test suite:**
  ```sh
  cargo test --release --offline
  ```

## License

MIT — see [`LICENSE`](LICENSE). Please cite Zhang et al., *Nature Methods* 19, 1109–1115 (2022) when using US-align results.
