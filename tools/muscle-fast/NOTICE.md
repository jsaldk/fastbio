# Notices & Attribution

## MUSCLE 5 (Upstream Algorithm & Specification)

- **Original Tool:** [MUSCLE 5](https://github.com/rcedgar/muscle) (v5.3)
- **Original Author:** Robert C. Edgar
- **Citation:** Robert C. Edgar (2022), *"Muscle5: High-accuracy alignment ensembles enable unbiased assessments of sequence homology and phylogeny"*, *Nature Communications* 13, 6968. DOI: [10.1038/s41467-022-34630-w](https://doi.org/10.1038/s41467-022-34630-w)
- **License:** GNU General Public License v3.0 (GPL-3.0)

This native Rust + C SIMD + CUDA implementation is provided purely for convenience and runtime speed — all scientific credit belongs to Robert C. Edgar. Please cite the MUSCLE 5 paper when using this tool.

## GNU C Library `expf` Reference Routine

- `csrc/muscle_core.h` (`mf_expf`) reproduces the IEEE-754 single-precision exponential polynomial and lookup table from glibc 2.35 (`sysdeps/ieee754/flt-32/e_expf.c`, `e_exp2f_data.c`, LGPL-2.1-or-later, Szabolcs Nagy / ARM optimized-routines) so GPU and CPU backends match the upstream static Linux binary bit-for-bit.
