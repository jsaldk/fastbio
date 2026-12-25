# fieldtools-fast

> **Original Tool:** [FieldTools](https://github.com/bunzela/FieldTools) (`FieldTools.py`, electric fields from MD trajectories)  
> **Original Authors:** H. Adrian Bunzel (`bunzela`) and co-authors  
> **Paper:** Jabeen H, Beer M, Spencer J, van der Kamp MW, Bunzel HA, Mulholland AJ. *Electric Fields Are a Key Determinant of Carbapenemase Activity in Class A β-Lactamases*. *ACS Catalysis*, 2024. <https://doi.org/10.1021/acscatal.3c05302> (preprint: *bioRxiv* 2023, <https://doi.org/10.1101/2023.11.04.565607>)  
> **Upstream License:** MIT License  
>
> *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!*

---

`fieldtools-fast` is a clean-room Rust rewrite of `FieldTools.py`: electric fields (and, with
`-energy_out`, electrostatic potential energies) at atoms or along bonds, per residue, solvent
group, protein and total, for every frame of an MD trajectory. It runs on the CPU (AVX-512 /
AVX2+FMA / scalar, picked at run time) or on an NVIDIA GPU (CUDA 13 or CUDA 12, loaded with
`dlopen`). The GPU and CPU give **byte-identical output files**.

## Speed (Before → After)

Before = unmodified upstream `FieldTools.py` in its own Python environment (MDAnalysis, NumPy).
Input: the upstream KPC example (`KPC.nc` + `KPC.parm7`, 43,647 atoms, 10 frames, 2 targets:
one bond and one atom, with `-energy_out`), and a 1,000-frame stress trajectory made from it
(the 10 frames cycled; 524 MB NetCDF3). Wall time of the whole command, peak resident memory,
median of 3–5 runs.

```text
GPU  (NVIDIA RTX PRO 6000 Blackwell, 1 host core; --device cuda, FP64)
Input          Upstream Python     fieldtools-fast    Speedup   Throughput        RAM (Py -> fast)      GPU memory
KPC 10 fr      5.14 s              0.88 s             5.8x      11 frames/s       105 MB -> 119 MB      37 MiB buffers
KPC 1000 fr    424.6 s             1.18 s             360x      847 frames/s      1236 MB -> 1038 MB    512 MiB buffers

CPU  (Intel Xeon Platinum 8480C, AVX-512, 32 threads; --device cpu, same machine as the Python runs)
KPC 10 fr      5.14 s              0.026 s            198x      385 frames/s      105 MB -> 18 MB       -
KPC 1000 fr    424.6 s             0.140 s            3033x     7,140 frames/s    1236 MB -> 1020 MB    -
KPC 1000 fr    424.6 s             0.508 s (1 thr)    836x      1,970 frames/s    1236 MB -> 1031 MB    -
```

### v0.1.0 → v0.2.0 CPU Upgrade (Streaming NetCDF3 + Zero-Alloc Kernel)

v0.2.0 replaces whole-trajectory `mmap` + 3,000 per-frame heap allocations on the CPU path with
per-worker `pread` streaming into L2-hot reusable buffers, branchless big-endian `f32` decoding,
frame-major target evaluation (each frame decoded once for all targets), cached runtime SIMD
capability detection, residue-cached component lookup, and batched pickle v2 writes. Measured on
an AMD EPYC 7452 (AVX2+FMA, `--device cpu`, FP64, 524 MB 1,000-frame KPC NetCDF3, median of 3
runs):

```text
Threads    v0.1.0 Wall   v0.2.0 Wall   Speedup   v0.1.0 Peak RSS   v0.2.0 Peak RSS   RSS Reduction
1 thread   0.83 s        0.33 s        2.52x     1,032 MB          26.5 MB           39.0x smaller
8 threads  0.29 s        0.14 s        2.07x     1,025 MB          38.8 MB           26.4x smaller
16 threads 0.28 s        0.14 s        2.00x     1,017 MB          42.8 MB           23.8x smaller
```

All outputs are byte-identical (`cmp`) to v0.1.0 across 1, 8, and 16 threads and across scalar,
AVX2+FMA, and AVX-512 paths.

* **Why the GPU row is slower than the CPU row.** The field arithmetic is small: 1,000 frames ×
  43,647 atoms × 2 targets take 22–28 ms on 32 CPU threads and 95–145 ms on the GPU (mostly
  copying 524 MB of coordinates). Creating the CUDA context takes 0.4–1.4 s per process. So
  `--device auto` (the default) uses the GPU only when a cost model predicts the CPU field pass
  to take over 1 s (about 400 M atom-frame-target terms per CPU core). On these inputs `auto`
  runs on the CPU.
* The trajectory is memory-mapped and decoded on all threads, so most of the remaining CPU time
  is reading the file; the resident memory of the 1,000-frame runs is mostly that mapped file.
* Upstream Python used several cores through NumPy (425 % CPU on the 10-frame run).
* GPU timings were taken on a GPU node that gave the job a single CPU core; the Python baseline
  ran on the Xeon machine. Single runs on shared nodes show the order of magnitude, not a tight
  confidence interval.

## Parity

* **GPU == CPU, byte for byte.** Field and energy pickles are identical (`cmp`) between the CPU
  path, the CUDA 13 library and the CUDA 12 library, for FP64 and `--precision fp32`, 10 and
  1,000 frames, and `-TIP4P True`, on NVIDIA RTX PRO 6000 Blackwell (sm_120), NVIDIA L40 (sm_89)
  and NVIDIA RTX A5000 (sm_86).
* **CPU == CPU.** AVX-512, AVX2+FMA and scalar code give bit-identical sums (unit-tested on
  random runs of 0 to 4,099 atoms), and 1, 7 and 32 threads give identical files. The outputs are
  byte-identical to the previous CPU-only release.
* **vs upstream Python.**
  * `-TIP4P True` (upstream computes in FP64): max_abs **3.2e-12** MV/cm (fields) and 5.3e-12
    kJ/mol (energies), Pearson r = 1.000000000000000.
  * Default path: max_abs 2.2e-3 MV/cm (fields up to 203 MV/cm), r = 0.99999999999; on 1,000
    frames max_abs 2.7e-3, r = 0.999999999993. Upstream keeps the coordinates in `float32` on
    this path and accumulates there; `fieldtools-fast` uses FP64 throughout.

How the GPU stays exact: the CPU sums each contiguous run of source atoms in a fixed order (4
FP64 lanes, `(l0 + l1) + (l2 + l3)`, then the remaining atoms one by one; fused multiply-adds
in the lanes, plain arithmetic in the tail). The GPU computes every atom's term in parallel
with the same rounding steps (explicit round-to-nearest intrinsics, `--fmad=false`), then one
thread per run adds the terms in exactly that order. Per-residue, protein, solvent and total
aggregation runs on the host with the CPU code.

## Drop-In Usage

```bash
# Upstream syntax
fieldtools-fast -nc KPC.nc -parm KPC.parm7 -target field_target.dat \
  -exclude_atoms exclude_mask.dat -out KPC_field.pkl -energy_out KPC_energy.pkl

# Device and threads
fieldtools-fast ... --device cuda --gpu 0 -verbose True
CUDA_VISIBLE_DEVICES="" fieldtools-fast ... --device auto -t 8
```

Optional flags: `-TIP4P True`, `-solvent WAT,Na+,Cl-`, `-t <threads>`, `--precision fp64|fp32`,
`--format auto|pkl|json|tsv|csv`, `--device auto|cuda|cpu`, `--gpu <index>`, `-verbose True`
(backend, CUDA library, init / GPU time and device memory on stderr). `--device cuda` fails with
a clear message when no GPU is usable; `auto` falls back to the CPU.

Formats: Amber NetCDF3 (`CDF\x01` / `CDF\x02`), CHARMM/NAMD/OpenMM DCD, PDB, PQR, and Amber
`.parm7`/`.prmtop`. Output pickles are standard Python pickle v2 (`dict[str, dict[str,
list[float]]]`), written without Python. `-use_qm_charges` is implemented with matching file
parsing but was not benchmarked against an upstream QM-charge fixture.

The CUDA libraries are looked up in `$FIELDTOOLS_FAST_CUDA_DIR`, next to the binary, and in
`../lib`; `libfieldtools_cuda.so` (CUDA 13) is tried first, then `libfieldtools_cuda_cu12.so`.

## Requirements & Build

The binary has no crate dependencies and links only `libc`, `libm` and `libgcc_s`. The CUDA
libraries link the CUDA runtime statically and need only the NVIDIA driver at run time.

```bash
cargo build --release
cargo test --release
# optional GPU backends: CUDA 13 (sm_75..sm_120 + compute_120 PTX), CUDA 12 (sm_75..sm_90 + compute_90 PTX)
scripts/build_cuda.sh target/release [cuda13_root] [cuda12_root]
```
