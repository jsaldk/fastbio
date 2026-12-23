# NOTICE

mmseqs-fast is a reimplementation of [MMseqs2](https://github.com/soedinglab/MMseqs2)
(release 18-8cc5c). Scientific credit for the algorithms belongs to the MMseqs2 authors; see
README.md for the papers to cite.

## Files copied from MMseqs2

The following data files are verbatim copies of files distributed with MMseqs2 and are used
under the MMseqs2 MIT License reproduced below:

| File in this repository | Upstream file (MMseqs2 18-8cc5c) | Used for |
|---|---|---|
| `src/cluster/CovSeqidQscPercMinDiag.lib` | `data/resources/CovSeqidQscPercMinDiag.lib` | linclust ungapped score-per-column threshold (`--cov-mode 0`) |
| `src/cluster/CovSeqidQscPercMinDiagTargetCov.lib` | `data/resources/CovSeqidQscPercMinDiagTargetCov.lib` | same, target-coverage modes (`--cov-mode 1..5`) |
| `data/blosum62.out` | `data/blosum62.out` | substitution matrix |
| `data/VTML80.out` | `data/VTML80.out` | k-mer seed substitution matrix |

## MMseqs2 license

```
The MIT License (MIT)
=====================

Copyright © 2024 The MMseqs2 Development Team

Permission is hereby granted, free of charge, to any person
obtaining a copy of this software and associated documentation
files (the “Software”), to deal in the Software without
restriction, including without limitation the rights to use,
copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.
```
