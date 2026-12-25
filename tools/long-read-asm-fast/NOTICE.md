# Third-Party Notices and License Separation

`long-read-asm-fast` is clean-room MIT-licensed standard-library Rust code. It does not vendor, bundle, link, or derive source code from Flye, hifiasm, minimap2, samtools, or fastgz.

## External Upstream References

- **Flye**
  - Repository: `https://github.com/mikolmogorov/Flye`
  - Upstream License: BSD-3-Clause
  - Integration: Separate adapter/manifest layer (`src/adapters/flye.rs`) modeling upstream CLI presets and stage ordering only. No Flye source code is included.
  - Local Pin Status: Unpinned (no local `flye` checkout or binary found in the benchmark environment).

- **hifiasm**
  - Repository: `https://github.com/chhylp123/hifiasm`
  - Upstream License: MIT
  - Integration: Separate adapter/manifest layer (`src/adapters/hifiasm.rs`) modeling upstream CLI options and stage ordering only. No hifiasm source code is included.
  - Local Pin Status: Unpinned (no local `hifiasm` checkout or binary found in the benchmark environment).

- **FastBio Sibling Tools (referenced by manifest only, not linked)**
  - `minimap2-fast` (MIT, `tools/minimap2-fast`): Compatible candidate for overlap/alignment stages where upstream invokes a matching minimap2 CLI contract.
  - `samtools-fast` (MIT, `tools/samtools-fast`): Compatible candidate for BAM/SAM/FASTA indexing, sorting, and depth stages.
  - `fastgz`: Referenced as optional compressed-input pre-stage; not installed in the current environment.
