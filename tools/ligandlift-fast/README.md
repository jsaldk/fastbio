# ligandlift-fast

> **Original Tool:** [BioLiP2 / mmCIF2BioLiP](https://github.com/kad-ecoli/mmCIF2BioLiP) by **Chengxin Zhang, Lydia Freddolino, and Yang Zhang (Zhang-Freddolino Lab)** and the LigandLift authors  
> **Paper:** [*BioLiP2: an updated structure database for biologically relevant ligand–protein interactions* (*Nucleic Acids Research* 2024)](https://doi.org/10.1093/nar/gkad630) · **Upstream License:** BSD-2-Clause  
> **Credits:** This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Thank you for creating and sharing this database and tool; please cite their paper!

A pure Rust, zero-dependency `mmap` rewrite of the **LigandLift** (BioLiP2+) database query engine plus native 3D Kabsch superposition (Horn's quaternion method) and spatial-hash clash detection for holo-template ligand transfer. CPU-only (`0.00 GiB` VRAM).

## Speed and Memory: Before vs After

Benchmarked on 100 BioLiP2 database queries (single CLI + batch) and 120 3D Kabsch/clash transfers against upstream Python/DuckDB LigandLift.

| Mode | Workload | Speedup | Time (Before -> After) | Memory (Before -> After) | Throughput | Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CPU** | Batch 100 BioLiP2 queries | **598.4x** vs Python API | `2.472 s -> 4.13 ms` | DuckDB/Python -> `1.4 GB` zero-copy `mmap` (`0 GiB` VRAM) | `24,211 q/s` | `40/40` byte-exact |
| **CPU** | Single CLI query (100-q mean) | **167.1x** vs upstream CLI | `344.52 ms -> 2.06 ms` | Python startup -> instant `mmap` | `485 q/s` | `40/40` byte-exact |
| **CPU** | 3D Kabsch + clash transfer (8t) | **46.1x** vs Python ref | `3.013 s -> 0.0654 s` (120 xfers) | `0.00 GiB` VRAM | `1,834 xfer/s` | `6/6` (`<4.4e-7` A, exact clashes) |
| **CPU** | 3D Kabsch + clash transfer (1t) | **9.2x** vs Python ref | `3.013 s -> 0.3281 s` (120 xfers) | `0.00 GiB` VRAM | `365.7 xfer/s` | `6/6` (`<4.4e-7` A, exact clashes) |

## Drop-In Usage

```bash
# Same subcommands as upstream ligandlift (or use wrappers/ligandlift for --db support)
ligandlift-fast uniprot P00533
ligandlift-fast pdb 101m --chain A
ligandlift-fast ligand ATP --nr --limit 50
ligandlift-fast --format json assembly 101m

# Native 3D Kabsch + clash ligand transfer
ligandlift-fast transfer --query query.pdb --donor-site 101m:A:BS01 -o transferred.pdb
ligandlift-fast transfer --batch tasks.tsv --threads 8
```

## Requirements and Build

- **Runtime:** Linux `x86_64`, zero external shared libraries (`libc`, `libgcc_s` only; no DuckDB or Python).
- **Database pack:** Compile once from local BioLiP2 DuckDB via `python3 tools/export_pack.py --db <dir> --out ligandlift.llpack` (`~1.4 GB`).
- **Build:** `cargo build --release`.
