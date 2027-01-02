# BGZF size field

Run from the repository root with Z3 and Lean 4. CI pins both GitHub release archives by SHA-256.

- `python3 assurance/fastgz/proof.py` extracts the BSIZE constants and
  checks the size guard and round trip over positive 64-bit lengths using
  local Z3. It tests three seeded defects. `lean assurance/fastgz/proof.lean`
  separately checks the natural-number lemma. Neither verifies the entire codec.
