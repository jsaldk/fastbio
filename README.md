# fastbio

FastBio accelerates bioinformatics and protein modeling tools with native Rust, C and CUDA implementations. Run a single tool on CPU or use a supported NVIDIA GPU. The [Python runners](#python-runners) reuse upstream model checkpoints.

[Install a tool](#install-a-single-tool) · [Build the suite](#build-the-full-suite) · [Additional tools](#additional-tools) · [Credits and licenses](#original-tools-authors-and-papers)

> **All scientific credit belongs to the original authors.** Please cite their papers and follow each project's license. FastBio was inspired by [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda) by [Sergey Ovchinnikov](https://github.com/sokrypton).

## Native tools

Choose a tool for its commands and examples. Expand a group to compare speed, memory use and agreement with the upstream version.

<details>
<summary>CPU and GPU options and benchmark notes</summary>

Native tools run on CPU by default. Supported builds use AVX2, AVX-512 or AMX-BF16 where available. Tools with GPU support load CUDA 12 or 13 at runtime. Check the tool page for its device flags (`--device cpu`, `--device gpu`, `--device auto` or `--gpu 1`).

In the tables, `thr` means CPU threads and `n/r` means upstream RAM was not recorded separately. Check each row for the baseline version, workload and parity measure.

</details>

<details>
<summary>Peak speedup chart for 73 featured tools (log scale)</summary>
<p align="center">
  <img src="assets/speedup_overview.svg" alt="FastBio Peak Speedups Overview" width="100%">
</p>
</details>

### Sequence search and clustering

[MMseqs2](tools/mmseqs-fast/README.md) · [DIAMOND](tools/diamond-fast/README.md) · [CD-HIT](tools/cdhit-fast/README.md) · [BLASTP](tools/blastp-fast/README.md) · [PSI-BLAST](tools/psiblast-fast/README.md) · [DELTA-BLAST](tools/deltablast-fast/README.md) · [RPS-BLAST](tools/rpsblast-fast/README.md) · [FASTA3](tools/fasta3-fast/README.md)

<details>
<summary>Benchmarks · Sequence search and clustering</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><b><a href="tools/mmseqs-fast/README.md">mmseqs-fast</a></b><br><sub>MMseqs2 18-8cc5c (v0.3.0) · <a href="https://github.com/soedinglab/MMseqs2">Code</a> · <a href="https://doi.org/10.1038/s41467-018-04964-5">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-9-9-8x.svg" alt="2.9-9.8x"><br><sub>9.4–9.8× <code>linclust</code> · 3.9× <code>linsearch</code> · 1.37× <code>easy-cluster</code> (<code>pref2</code> 1.93×) vs v0.2</sub></td>
      <td><sub>7.31s → <b>0.75s</b> (344k <code>linclust</code>) · 3.08s → <b>2.25s</b> (<code>easy-cluster</code>)</sub></td>
      <td><sub>618M → <b>407M</b> (−34% v0.2, 0 VRAM)</sub></td>
      <td><sub>32/32 CPU + 8/8 GPU · 31/31 tests · bit-exact</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-5-9-20-9x.svg" alt="5.9-20.9x"><br><sub>20.9× <code>search</code> pref1 (L4/L40; 11.8× A5000) · 5.9–6.4× <code>linclust</code> · 3.1–3.9× <code>cluster</code></sub></td>
      <td><sub>15.4s → <b>0.74s</b> (L4 pref1) · 15.4s → <b>2.62s</b> (<code>linclust</code>)</sub></td>
      <td><sub><b>1.56G</b> VRAM (<code>--gpu 1</code> CUDA 13/12 <code>dlopen</code>)</sub></td>
      <td><sub>CPU=CU13=CU12 exact · ARI=1.0</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/diamond-fast/README.md">diamond-fast</a></b><br><sub>DIAMOND 2.1.24 · <a href="https://github.com/bbuchfink/diamond">Code</a> · <a href="https://doi.org/10.1038/s41592-021-01101-x">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-1-7-4-0x.svg" alt="1.7-4.0x"><br><sub>1.58× <code>--sensitive</code> (2.69× v0.1, seed 3.09×) · 1.55× default (16t, v0.2.0) · v0.3.0: 1.36× <code>--sens</code> (8t) · 1.35× def (1t) · SW 2.34× vs v0.2.0</sub></td>
      <td><sub>14.1s → <b>8.94s</b> (<code>--sens</code>) · 5.30s → <b>3.42s</b> (def)</sub></td>
      <td><sub>1152M → <b>587M</b> <code>makedb</code> (−49%, 0 VRAM)</sub></td>
      <td><sub>100% SHA-256 bit-exact vs v0.1.0</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-5-7-15-4x.svg" alt="5.7-15.4x"><br><sub>15.36× <code>--sensitive</code> · 5.73× default vs 16t (49× vs 1t, L40; 11.7× L4; 9.9× A5000)</sub></td>
      <td><sub>35.2s → <b>2.29s</b> (L40 <code>--sens</code>) · 6.65s → <b>1.16s</b></sub></td>
      <td><sub>966–1023M → <b>496–632M</b> + <b>0.57–0.68G</b> VRAM</sub></td>
      <td><sub>CPU=CU13=CU12 exact (L40/L4/A5000)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/cdhit-fast/README.md">cdhit-fast</a></b><br><sub>CD-HIT 4.8.1 · <a href="https://github.com/weizhongli/cdhit">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btl158">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-7-6x-geomean.svg" alt="7.6x geomean"><br><sub>1.8–15.9× matched (12t, L40) · up to 100.8× vs 1t</sub></td>
      <td><sub>16.6s → <b>2.72s</b> (sp100k c90 g1) · 9–16× at c50–70</sub></td>
      <td><sub><b>4.5G</b> VRAM (sp100k)</sub></td>
      <td><sub>12/12 + 18/18 byte-identical (incl. 10k aa reps)</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-4-2x-geomean.svg" alt="4.2x geomean"><br><sub>17.2× <code>p_c90</code> · 8.6× <code>d_c95</code> (16t, v0.3.0: 2.06× 1t / 1.27× 16t vs v0.2.0)</sub></td>
      <td><sub>3.46s → <b>0.23s</b> (<code>p20k</code>) · 7.06s → <b>0.73s</b> (<code>d20k</code>)</sub></td>
      <td><sub>385M → <b>247M</b> (<code>c90</code>) · 191M → <b>83M</b> (0 VRAM)</sub></td>
      <td><sub>5/5 byte-identical vs stock <code>-T 1</code></sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/blastp-fast/README.md">blastp-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 · <a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1186/1471-2105-10-421">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-4-7-52-4x.svg" alt="4.7-52.4x"><br><sub>4.7–4.9× 100q · 6.6× 500q (8.3× 44k-aa) · 52.4× RTX 5090</sub></td>
      <td><sub>36.3s → <b>7.38s</b> (100q L40) · 1710s → <b>258s</b> (500q)</sub></td>
      <td><sub>0.35G → <b>0.84G</b> RAM + <b>0.52G</b> VRAM (−5.6×)</sub></td>
      <td><sub>100% byte-identical <code>cmp</code> (34/34 verified)</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-1-1-2-4x.svg" alt="1.1-2.4x"><br><sub>1.69× <code>sprot100k</code> (16t) · 1.58× (8t) · v0.3.0: 1.01–1.02× (−2M RSS) vs v0.2.0</sub></td>
      <td><sub>20.77s → <b>14.66s</b> (500q, 8t) · <b>1.67s</b> (100q, 16t)</sub></td>
      <td><sub>45M (500q) · 27.5M → <b>25.5M</b> (1t, 0 VRAM)</sub></td>
      <td><sub>100% byte-identical <code>cmp</code> (1t=16t=stock)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/psiblast-fast/README.md">psiblast-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>psiblast</code>) · <a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1093/nar/25.17.3389">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-5-3-6x.svg" alt="2.5-3.6x"><br><sub>3.61× R1 / 2.93× R3 (50k) · 3.06× R3 (100q × 575k Swiss-Prot 16t, default CPU) · v0.2.0: 2.64× q20 R3 / 2.58× R1 (16t) vs v0.1.0</sub></td>
      <td><sub>169.8s → <b>55.4s</b> (100q R3) · 13.7s → <b>3.8s</b> (50k R1)</sub></td>
      <td><sub>747 KB bin (valid <code>-out_ascii_pssm</code>, 0 VRAM)</sub></td>
      <td><sub>98.6–99.7% R1 (r=0.998+) · 91.4% R3 · 1t=16t</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-6x.svg" alt="2.6x"><br><sub>2.60× R3 L40 (100q × 575k Swiss-Prot; L4/L40/RTX PRO 6000 verified)</sub></td>
      <td><sub>169.8s → <b>65.3s</b> (100q R3 L40)</sub></td>
      <td><sub><b>~0.40G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>CPU=CU13=CU12 exact (v4/v5 DB &amp; PSSM)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/deltablast-fast/README.md">deltablast-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>deltablast</code>; completes 100% BLAST+!) · <a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1186/1745-6150-7-12">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-2-14-1x.svg" alt="2.2-14.1x"><br><sub>14.07× vs 1t / 2.84–3.46× vs 16t (100k DB) · 3.16× 2-iter · 2.19× 575k · v0.2.0: 1.43× 2-iter (16t) · 1.22× (8t) vs v0.1.0</sub></td>
      <td><sub>40.23s/8.11s → <b>2.86s</b> (q50) · 69.00s → <b>19.95s</b> (q500)</sub></td>
      <td><sub>95M → <b>165M</b> RAM (0 VRAM, AVX-512 / AVX2)</sub></td>
      <td><sub>96.8–97.0% rec (r=0.995) · 98.1% domain rec</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-8-2-9x.svg" alt="2.8-2.9x"><br><sub>2.93× L40 / 2.82× A5000 vs 1t (1-CPU Slurm cgroup)</sub></td>
      <td><sub>40.23s → <b>13.73s</b> (L40) · <b>14.25s</b> (A5000)</sub></td>
      <td><sub><b>0.41–0.60G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100% SHA-256 CPU=L40=A5000 CU13=CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/rpsblast-fast/README.md">rpsblast-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>rpsblast</code> / <code>rpstblastn</code> / <code>makeprofiledb</code>) · <a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1186/1471-2105-10-421">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-12-3-15-8x.svg" alt="12.3-15.8x"><br><sub>15.8× <code>rpsblast</code> 2k · 15.6× 10k · 12.3× <code>rpstblastn</code> 6-frame (16t, default CPU) · v0.2.0: 1.17× <code>rpstblastn</code> (8t/16t) · 1.11× 5k (16t) vs v0.1.0</sub></td>
      <td><sub>55.30s → <b>3.54s</b> (10k) · 11.08s → <b>0.90s</b> (<code>rpstblastn</code>)</sub></td>
      <td><sub>56M → <b>82M</b> RAM (0 VRAM)</sub></td>
      <td><sub>97.5–99.2% rec (r=0.996–1.0) · <code>makeprofiledb</code> 100% exact</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-7-7-9-5x.svg" alt="7.7-9.5x"><br><sub>9.53× L40 10k · 9.47× L40 <code>rpstblastn</code> · 8.6–9.3× A5000</sub></td>
      <td><sub>55.30s → <b>5.80s</b> (L40) · 11.08s → <b>1.17s</b> (L40)</sub></td>
      <td><sub><b>0.33–0.58G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100% SHA-256 CPU=L40=A5000 CU13=CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/fasta3-fast/README.md">fasta3-fast</a></b><br><sub>FASTA3 v3.4t23 (<code>ssearch</code> / <code>fasta3</code>) · <a href="https://github.com/wrpearson/fasta36">Code</a> · <a href="https://doi.org/10.1073/pnas.85.8.2444">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-14-8-330-5x.svg" alt="14.8-330.5x"><br><sub>330.5× vs 1t / 169.0× vs 16t <code>ssearch</code> (20×10k BL50) · 96.0× DNA <code>-n</code> · 14.8× <code>fasta</code> · v0.2.0: 1.41× DNA (16t) · 1.12× <code>fasta</code> (16t) vs v0.1.0</sub></td>
      <td><sub>241.0s → <b>0.73s</b> (16t) · 48.8s → <b>0.51s</b> (DNA <code>-n</code>)</sub></td>
      <td><sub><b>18.5M</b> RAM (0 VRAM)</sub></td>
      <td><sub>100.00% exact raw SW (BL50/BL62/PAM250/DNA)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-76-1-83-4x.svg" alt="76.1-83.4x"><br><sub>83.4× A5000 · 82.9× A40 · 76.1× L40 vs 1t (exact SW 20×10k BL50)</sub></td>
      <td><sub>241.0s → <b>2.89s</b> (A5000) · <b>2.91s</b> (A40) · <b>3.17s</b> (L40)</sub></td>
      <td><sub><b>0.26–0.53G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>11-way CPU=CU13=CU12 byte-exact</sub></td>
    </tr>
  </tbody>
</table>

</details>

### Structure search and alignment

[Foldseek](tools/foldseek-fast/README.md) · [FoldMason](tools/foldmason-fast/README.md) · [TM-align](tools/tmalign-fast/README.md) · [US-align](tools/usalign-fast/README.md) · [LoL-align](tools/lolalign-fast/README.md)

<details>
<summary>Benchmarks · Structure search and alignment</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><b><a href="tools/foldseek-fast/README.md">foldseek-fast</a></b><br><sub>Foldseek (v0.3.0) · <a href="https://github.com/steineggerlab/foldseek">Code</a> · <a href="https://doi.org/10.1038/s41587-023-01773-0">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-3-12-5x.svg" alt="2.3-12.5x"><br><sub>15.0× <code>cluster</code> (1.76× v0.2) · 12.25× <code>easy-cluster</code> · 7.56× <code>easy-search</code> (8t)</sub></td>
      <td><sub>3.15s → <b>0.21s</b> (<code>cluster</code>) · 1.21s → <b>0.16s</b> (<code>k-mer</code>)</sub></td>
      <td><sub>861M → <b>12M</b> RAM (−72×, 0 VRAM)</sub></td>
      <td><sub>100% SHA-256 bit-exact vs v0.2.0 (1t=8t=16t)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-8-0-23-9x.svg" alt="8.0-23.9x"><br><sub>23.9× vs stock / 9.7× vs v0.1 (195k CATH50) · 11.1× <code>cluster -tm 0.5</code></sub></td>
      <td><sub>48.5s → <b>1.82–2.03s</b> (L4/L40/A5000 ungapped)</sub></td>
      <td><sub><b>0.52–0.76G</b> VRAM (−8.3×, <code>--gpu 1</code>)</sub></td>
      <td><sub>CPU=CU13=CU12 exact (incl. TM+LDDT+CIGAR)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/foldmason-fast/README.md">foldmason-fast</a></b><br><sub>FoldMason (v0.3.0) · <a href="https://github.com/steineggerlab/foldmason">Code</a> · <a href="https://doi.org/10.1038/s41587-026-03030-6">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-3-0-58-0x.svg" alt="3.0-58.0x"><br><sub>24.0× <code>easy5</code> (3.0× v0.2) · 15.1× <code>hom200</code> · 2.54× <code>ref3</code> (16t, v0.3.0)</sub></td>
      <td><sub>0.24s → <b>0.01s</b> (<code>easy5</code>) · 3.32s → <b>0.22s</b> (<code>hom200</code>)</sub></td>
      <td><sub>1124M → <b>5.0M</b> RAM (−225×, 0 VRAM)</sub></td>
      <td><sub>100% BYTE-EXACT vs v0.2.0 (1t=16t)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-7-6-14-3x.svg" alt="7.6-14.3x"><br><sub>13.7× L4 / 11.8× L40 (<code>cath_800</code>, 337 GCUPS) · 14.3× <code>--refine-iters 5</code></sub></td>
      <td><sub>24.0s → <b>1.75s</b> (L4) · 17.9s → <b>1.51s</b> (L40)</sub></td>
      <td><sub>643–1206M → <b>182M</b> + <b>0.20–0.43G</b> VRAM</sub></td>
      <td><sub>CPU=CU13=CU12 exact (IEEE-754 LDDT)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/tmalign-fast/README.md">tmalign-fast</a></b><br><sub>TM-align 20190822 (v0.2.0) · <a href="https://zhanggroup.org/TM-align/">Code</a> · <a href="https://doi.org/10.1093/nar/gki524">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-24-31x.svg" alt="24-31x"><br><sub>vs serial TMalign · FP64-bound (A5000)</sub></td>
      <td><sub>1415.7s → <b>45.3s</b> (4,950 pairs, A5000)</sub></td>
      <td><sub>26M → <b>155M</b> RAM + 0.40G VRAM</sub></td>
      <td><sub>4,950/4,950 byte-identical</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-134-137x.svg" alt="134-137x"><br><sub>128 thr · +1.43× 1v200 / +1.38× ava32 (v0.2)</sub></td>
      <td><sub>1415.7s → <b>10.4s</b> (4,950 pairs) · 0.20→<b>0.14s</b> (1v200)</sub></td>
      <td><sub>30M → <b>3M</b> ava32 (−10×, 0 VRAM)</sub></td>
      <td><sub>100% byte-identical (TM, RMSD, alignment)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/usalign-fast/README.md">usalign-fast</a></b><br><sub>US-align 20220511 (v0.2.0) · <a href="https://zhanggroup.org/US-align/">Code</a> · <a href="https://doi.org/10.1038/s41592-022-01585-1">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-25-3-75-7x.svg" alt="25.3-75.7x"><br><sub>75.7× 100×100 (+1.29× v0.2, −45% RSS) · 25.3× multimer</sub></td>
      <td><sub>146.1s → <b>1.93s</b> (4,950 pairs) · 9.68s → <b>0.13s</b> (SCOPe)</sub></td>
      <td><sub><b>2–9M</b> RAM (651 KB bin, 0 VRAM)</sub></td>
      <td><sub>r=0.9994 (|ΔTM|=0.00056) · exact Hungarian chains</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-19-7-56-0x.svg" alt="19.7-56.0x"><br><sub>56.0× L40 · 41.3× A5000 · 31.8× A40 · 19.7× L4 (4,950 pairs, CUDA 13/12)</sub></td>
      <td><sub>146.1s → <b>2.61s</b> (L40) · <b>3.54s</b> (A5000)</sub></td>
      <td><sub>180M RSS (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>CPU=CU13=CU12 exact (L40/A5000/A40/L4)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/lolalign-fast/README.md">lolalign-fast</a></b><br><sub>Foldseek <code>463739e</code> · <a href="https://github.com/steineggerlab/foldseek">Code</a> · <a href="https://doi.org/10.1038/s41592-026-03249-w">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-1-7-2-7x.svg" alt="1.7-2.7x"><br><sub>vs Foldseek 16 thr (no upstream GPU) · A5000 / L4</sub></td>
      <td><sub>449.4s → <b>166.5s</b> (250,000 pairs, A5000)</sub></td>
      <td><sub>612M → <b>905M</b> RAM + 14.0G VRAM</sub></td>
      <td><sub>250,000/250,000 rows identical</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-1-2-2-6x.svg" alt="1.2-2.6x"><br><sub>16 thr vs Foldseek <code>--alignment-type 3</code> · 1 thr 1.17× · v0.2.0: 1.11× (1t) · 1.09× (8t/16t) vs v0.1.0</sub></td>
      <td><sub>449.4s → <b>363.1s</b> (250,000 pairs, 16 thr)</sub></td>
      <td><sub>612M → <b>704M</b> RAM (0 VRAM)</sub></td>
      <td><sub>100% row-identical (LoLscore, prob, alignment)</sub></td>
    </tr>
  </tbody>
</table>

</details>

### Enzymes and binding sites

[CataPro](tools/catapro-fast/README.md) · [EnzyMM](tools/enzymm-fast/README.md) · [Squidly](tools/squidly-fast/README.md) · [fpocket](tools/fpocket-fast/README.md) · [AllMetal3D](tools/allmetal3d-fast/README.md)

<details>
<summary>Benchmarks · Enzymes and binding sites</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><b><a href="tools/catapro-fast/README.md">catapro-fast</a></b><br><sub>CataPro <code>680aae1</code> · <a href="https://github.com/zchwang/CataPro">Code</a> · <a href="https://doi.org/10.1038/s41467-025-58038-4">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-88-4x-gpu.svg" alt="88.4x GPU"><br><sub>461–3,537× vs CPU</sub></td>
      <td><sub>58.7s → <b>0.84s</b> (256 pairs)</sub></td>
      <td><sub>5.10G → <b>3.55G</b> VRAM (−30%)</sub></td>
      <td><sub>r = 0.99999996</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-7-3-56x.svg" alt="7.3-56x"><br><sub>CPU · 1.8× Ref GPU · v0.2.0: −32% RSS (1t) · 1.19× AVX2 SIMD (1t) · 1.08× OpenBLAS (16t) vs v0.1.0</sub></td>
      <td><sub>5.97s (5) → <b>10.5s</b> (64 pairs)</sub></td>
      <td><sub>n/r → <b>~4G</b> RAM (0 VRAM)</sub></td>
      <td><sub>r = 1.000000 (FP32)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/enzymm-fast/README.md">enzymm-fast</a></b><br><sub>EnzyMM v0.3.1 · <a href="https://github.com/RayHackett/enzymm">Code</a> · <a href="https://doi.org/10.64898/2026.02.10.705182">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-656x.svg" alt="656x"><br><sub>1 thr · 44.9× (64 thr)</sub></td>
      <td><sub>392s / 26.8s → <b>0.66s</b> (165 PDB)</sub></td>
      <td><sub>0 → <b>1.56G</b> VRAM</sub></td>
      <td><sub>411/411 bit-exact</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-300x.svg" alt="300x"><br><sub>1 thr · 20.5× (64 thr) · v0.2.0: 1.15× search (1t) · 1.05× (8t) vs v0.1.0</sub></td>
      <td><sub>392s / 26.8s → <b>1.31s</b> (64 thr)</sub></td>
      <td><sub>n/r → <b>~256M</b> RAM (0 VRAM)</sub></td>
      <td><sub>411/411 bit-exact</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/squidly-fast/README.md">squidly-fast</a></b><br><sub>Squidly <code>d4b102c</code> + ESM-2 3B · <a href="https://github.com/WRiegs/Squidly">Code</a> · <a href="https://www.biorxiv.org/content/10.1101/2025.06.13.659624v1">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-approx-53x.svg" alt="~53x"><br><sub>e2e · 4.1× less VRAM</sub></td>
      <td><sub>132s (2) → <b>4.79s</b> (4 seq)</sub></td>
      <td><sub>~25G → <b>6.16G</b> VRAM (−75%)</sub></td>
      <td><sub>r = 0.99999985, 4/4</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/neutral-cpu-fallback.svg" alt="CPU fallback"><br><sub>8 thr (OpenBLAS) · v0.2.0: 5.59× ESM2 / 5.42× e2e (8t) · 4.24× (16t) vs v0.1.0</sub></td>
      <td><sub><b>7.05s</b> ESM2 + 0.06s heads</sub></td>
      <td><sub>0 VRAM (OpenBLAS)</sub></td>
      <td><sub>Exact FP32 path</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/fpocket-fast/README.md">fpocket-fast</a></b><br><sub>fpocket 4.0 (v0.2.0) · <a href="https://github.com/Discngine/fpocket">Code</a> · <a href="https://doi.org/10.1186/1471-2105-10-168">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-132x.svg" alt="132x"><br><sub>150-PDB cohort (H200)</sub></td>
      <td><sub>425.1s → <b>3.23s</b> (150 PDB)</sub></td>
      <td><sub><b>592M</b> VRAM</sub></td>
      <td><sub>150/150 top pockets · 4,828/4,828 scores</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-14-4-395x.svg" alt="14.4-395x"><br><sub>1 thr 14.4× · 16 thr 62× (20p) / 395× (150p)</sub></td>
      <td><sub>5.60s → <b>0.09s</b> (20p, 16t) · 525.7s → <b>1.33s</b> (150p)</sub></td>
      <td><sub>0 VRAM (zero-Qhull)</sub></td>
      <td><sub>Exact score &amp; druggability vs fpocket 4.0</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/allmetal3d-fast/README.md">allmetal3d-fast</a></b><br><sub>AllMetal3D v0.7.3 · <a href="https://lcbc-epfl.github.io/allmetal3d/">Code</a> · <a href="https://doi.org/10.1101/2025.02.05.636627">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-13-9x.svg" alt="13.9x"><br><sub>e2e (RTX 5090)</sub></td>
      <td><sub>169s → <b>12.1s</b> (5 PDB, 246 box)</sub></td>
      <td><sub>n/r → <b>2.41G</b> VRAM (no cuFFT)</sub></td>
      <td><sub>r = 1.0000 (&lt;2.4e-6)</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-56-6x.svg" alt="56.6x"><br><sub>vs PyTorch CPU · v0.2.0: 1.73× wall / 1.85× infer (16t) · 1.72× (8t) vs v0.1.0</sub></td>
      <td><sub>Upstream fails → <b>1.19 box/s</b></sub></td>
      <td><sub>n/r → <b>~1G</b> RAM (0 VRAM)</sub></td>
      <td><sub>r = 1.0000 (2.2e-7)</sub></td>
    </tr>
  </tbody>
</table>

</details>

### Protein structure and energetics

[DSSP](tools/dssp-fast/README.md) · [PSIPRED](tools/psipred-fast/README.md) · [FreeSASA](tools/freesasa-fast/README.md) · [HBPLUS](tools/hbplus-fast/README.md) · [PROPKA](tools/propka-fast/README.md) · [FieldTools](tools/fieldtools-fast/README.md)

<details>
<summary>Benchmarks · Protein structure and energetics</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><b><a href="tools/dssp-fast/README.md">dssp-fast</a></b><br><sub>DSSP 2.0.4 · <a href="https://github.com/PDB-REDO/dssp">Code</a> · <a href="https://doi.org/10.1002/bip.360221211">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-40-49x.svg" alt="40-49x"><br><sub>1,393 PDB · 16 thr (10–13× vs 16 parallel mkdssp)</sub></td>
      <td><sub>80.0s → <b>1.64s</b> (1,393 PDB, A5000)</sub></td>
      <td><sub>15M/proc → <b>571M</b> RAM + 0.29G VRAM</sub></td>
      <td><sub>1,346/1,346 byte-identical</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-16-27x.svg" alt="16-27x"><br><sub>vs mkdssp 2.0.4 (16t) · v0.2.0 +17% wall / −14% acc</sub></td>
      <td><sub>0.21s → <b>0.18s</b> (250 PDB, 16t) · 2.89s → <b>2.55s</b> (1t)</sub></td>
      <td><sub>14M/proc → <b>5.0M</b> RAM (0 VRAM)</sub></td>
      <td><sub>100% byte-identical (SS, H-bond, ACC)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/psipred-fast/README.md">psipred-fast</a></b><br><sub>PSIPRED v4.0 (<code>psipred</code>/<code>psipass2</code>/<code>seq2mtx</code>/<code>chkparse</code>) · <a href="https://github.com/psipred/psipred">Code</a> · <a href="https://doi.org/10.1006/jmbi.1999.3091">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-27-5-526-5x.svg" alt="27.5-526.5x"><br><sub>526.5× 100-prot · 124× single 2,432aa · 27.5–48.5× single (16t, default CPU) · v0.2.0: 1.43× 100p / 1.18× 1000p (1t) · 1.12× (16t) vs v0.1.0</sub></td>
      <td><sub>68.45s → <b>0.13s</b> (100p) · 3.72s → <b>0.03s</b> (2432aa)</sub></td>
      <td><sub>15M → <b>22M</b> RAM (0 VRAM, 0 weights bundled)</sub></td>
      <td><sub>100/100 BYTE-EXACT (<code>Q3=1.0000</code>, <code>0.000</code> diff)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-85-6-152-1x.svg" alt="85.6-152.1x"><br><sub>152.1× A5000 (100p) · <b>582k aa/s</b> on 5k prot (2.36× faster than 16t CPU!)</sub></td>
      <td><sub>68.45s → <b>0.45s</b> (100p) · 7.71s → <b>3.26s</b> (5k A5k)</sub></td>
      <td><sub><b>0.12–0.17G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>301,583/301,583 Q3=100% · CU13==CU12 exact</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/freesasa-fast/README.md">freesasa-fast</a></b><br><sub>FreeSASA 2.2.1 · <a href="https://github.com/mittinatten/freesasa">Code</a> · <a href="https://doi.org/10.12688/f1000research.7931.1">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-5-1-64-2x.svg" alt="5.1-64.2x"><br><sub>55.2× 1brs LR · 1.34× v0.1 100p LR (1t) · 1.30× 16t · v0.2.0</sub></td>
      <td><sub>1.66s → <b>1.24s</b> (100p 1t) · 129ms → <b>99.5ms</b> (16t)</sub></td>
      <td><sub>28M → <b>2–14M</b> RAM (0 VRAM)</sub></td>
      <td><sub>SR 0.0 diff · LR rel 5.6e-8 · 1t=16t exact</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/hbplus-fast/README.md">hbplus-fast</a></b><br><sub>HBPLUS v3.2 (v0.2.0) · <a href="https://www.ebi.ac.uk/thornton-srv/software/HBPLUS/">Code</a> · <a href="https://doi.org/10.1006/jmbi.1994.1334">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-29-9-62-0x.svg" alt="29.9-62.0x"><br><sub>62.0× 200-PDB · +2.08× LARGE32 <code>.nb2</code> · +1.75× <code>.hb2</code> (v0.2)</sub></td>
      <td><sub>3.10s → <b>0.05s</b> (200 PDB) · 0.98s → <b>0.03s</b> (<code>7ua3A</code>)</sub></td>
      <td><sub>18M → <b>11.2M</b> RAM (0 VRAM, no static atom cap)</sub></td>
      <td><sub>98.6–100% HB F1 (0.000 Å MAE) · 99.97–100% <code>-N</code> F1</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-6-5-7x.svg" alt="2.6-5.7x"><br><sub>5.7× A5000 <code>7ua3A -N</code> · 2.6× 200-PDB batch (handles 2.09M contacts where stock crashes)</sub></td>
      <td><sub>3.18s → <b>0.56s</b> (<code>7ua3A -N</code> A5000)</sub></td>
      <td><sub><b>6–377M</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100% bit-exact CPU=L40=A5000 CU13=CU12</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/propka-fast/README.md">propka-fast</a></b><br><sub>PROPKA 3.5.1 · <a href="https://github.com/jensengroup/propka">Code</a> · <a href="https://doi.org/10.1021/ct100578z">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-29-5-956x.svg" alt="29.5-956x"><br><sub>104.7× 1brs cold · 1.20× v0.1 compute · 50p 16t −16% RSS · v0.2.0</sub></td>
      <td><sub>2.78s → <b>0.0265s</b> (1brs) · 65.7ms → <b>61.8ms</b> (50p, 16t)</sub></td>
      <td><sub>32M → <b>6.1M</b> (−12%) · 78M → <b>65M</b> (50p, 0 VRAM)</sub></td>
      <td><sub>5/5 + 50/50 byte-exact <code>.pka</code> (1t=16t)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/fieldtools-fast/README.md">fieldtools-fast</a></b><br><sub>FieldTools (2024) · <a href="https://github.com/bunzela/FieldTools">Code</a> · <a href="https://doi.org/10.1021/acscatal.3c05302">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-5-8-360x-gpu.svg" alt="5.8-360x GPU"><br><sub>vs Python · CUDA init bound</sub></td>
      <td><sub>5.14s / 425s → <b>0.88s / 1.18s</b> (10 / 1000 frames)</sub></td>
      <td><sub>105M / 1.2G → <b>119M / 1.0G</b> RAM · 37–512 MiB VRAM</sub></td>
      <td><sub>GPU == CPU byte-identical</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-198-3033x.svg" alt="198-3033x"><br><sub>vs Python (32 thr) · v0.2.0: 2.52× (1t, −39× RSS) · 2.07× (8t, −26× RSS) vs v0.1.0</sub></td>
      <td><sub>5.14s / 425s → <b>0.026s / 0.140s</b></sub></td>
      <td><sub>105M / 1.2G → <b>18M / 1.0G</b> RAM</sub></td>
      <td><sub>max_abs 3.2e-12 (TIP4P FP64)</sub></td>
    </tr>
  </tbody>
</table>

</details>

### Sequence alignment and trees

[MAFFT](tools/mafft-fast/README.md) · [MUSCLE](tools/muscle-fast/README.md) · [FAMSA](tools/famsa-fast/README.md) · [Clustal Omega](tools/clustalo-fast/README.md) · [ClustalW](tools/clustalw-fast/README.md) · [EMBOSS](tools/emboss-align-fast/README.md) · [FastTree](tools/fasttree-fast/README.md)

<details>
<summary>Benchmarks · Sequence alignment and trees</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><b><a href="tools/mafft-fast/README.md">mafft-fast</a></b><br><sub>MAFFT v7.526 · <a href="https://mafft.cbrc.jp/alignment/software/">Code</a> · <a href="https://doi.org/10.1093/molbev/mst010">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-77-189x.svg" alt="77-189x"><br><sub>DP · 4.6× e2e</sub></td>
      <td><sub>7.88s → <b>0.044s</b> (L-INS-i DP)</sub></td>
      <td><sub>0 → <b>0.51G</b> VRAM (518M)</sub></td>
      <td><sub>25/25 bit-exact</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-8-5-3x.svg" alt="2.8-5.3x"><br><sub>vs C MAFFT (16 thr)</sub></td>
      <td><sub>2.70s → <b>0.66s</b> (adeno L)</sub></td>
      <td><sub>287M → <b>2.0M</b> (FFT-NS-2)</sub></td>
      <td><sub>25/25 bit-exact</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/muscle-fast/README.md">muscle-fast</a></b><br><sub>MUSCLE v5.3 · <a href="https://github.com/rcedgar/muscle">Code</a> · <a href="https://doi.org/10.1038/s41467-022-34630-w">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-150-763x.svg" alt="150-763x"><br><sub>1 thr · 17–88× (16 thr)</sub></td>
      <td><sub>61.8s → <b>0.70s</b> (hemo 500)</sub></td>
      <td><sub>866M → <b>380M</b> + 0.52G VRAM</sub></td>
      <td><sub>100% exact (5/7 MD5)</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-3-5-5-9x.svg" alt="3.5-5.9x"><br><sub>vs MUSCLE 5.3 · v0.2.0 +67% <code>50x450</code> / −69–87% RSS</sub></td>
      <td><sub>1.57s → <b>0.94s</b> (50×450, 16t) · 0.81s → <b>0.69s</b></sub></td>
      <td><sub>507M → <b>67M</b> (−87%) · 887M → <b>192M</b> (−78%, 0 VRAM)</sub></td>
      <td><sub>100% SHA-256 exact (1t=16t=v0.1.0)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/famsa-fast/README.md">famsa-fast</a></b><br><sub>FAMSA 2 v2.5.2 (v0.4.0) · <a href="https://github.com/refresh-bio/FAMSA">Code</a> · <a href="https://doi.org/10.1038/s41587-026-03095-3">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-6-89x-e2e.svg" alt="6.89x e2e"><br><sub>42–348× tree</sub></td>
      <td><sub>22.7s → <b>3.29s</b> (100k LRR)</sub></td>
      <td><sub>0 → <b>0.34G</b> VRAM (O(N))</sub></td>
      <td><sub>16/16 bit-exact</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-4-4-6x.svg" alt="2.4-4.6x"><br><sub>e2e (32 thr)</sub></td>
      <td><sub>22.7s → <b>9.54s</b> (100k) · 4.23→<b>2.06s</b> (2k×500)</sub></td>
      <td><sub><b>37M</b> vs 372M (−9.9×, 0 VRAM)</sub></td>
      <td><sub>100% bit-exact (1t=16t)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/clustalo-fast/README.md">clustalo-fast</a></b><br><sub>Clustal Omega v1.2.4 (v0.2.0) · <a href="http://www.clustal.org/omega/">Code</a> · <a href="https://doi.org/10.1038/msb.2011.75">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-4-6-15-2x.svg" alt="4.6-15.2x"><br><sub>matched 16t (RTX 3070 Ti)</sub></td>
      <td><sub>85.3s → <b>5.60s</b> (long1000) · 11.4s → <b>1.56s</b> (hemo4188)</sub></td>
      <td><sub><b>9–20M</b> VRAM</sub></td>
      <td><sub>CU13 == CU12 == CPU == upstream MD5</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-10-2-28-3x.svg" alt="10.2-28.3x"><br><sub>matched 16t · +1.73–2.01× vs v0.1 (EPYC AVX2)</sub></td>
      <td><sub>439.5s → <b>15.5s</b> (long5000) · 23.1→<b>11.5s</b> (1t)</sub></td>
      <td><sub>350M → <b>302M</b> RAM (0 VRAM)</sub></td>
      <td><sub>100% bit-exact vs v0.1 &amp; upstream (1t=16t)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/clustalw-fast/README.md">clustalw-fast</a></b><br><sub>ClustalW 2.1 · <a href="http://www.clustal.org/clustal2/">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btm404">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-15-6-68-3x.svg" alt="15.6-68.3x"><br><sub>68.3× 300×300 · 60.6× 200×300 · 32× DNA/prot (16t; 4–5.5× 1t) · v0.2.0: 3.18× 50×200 · 1.39× UPGMA · 1.29× DNA (16t) vs v0.1.0</sub></td>
      <td><sub>56.6s → <b>0.83s</b> (300×300) · 24.6s → <b>0.41s</b> (200×300)</sub></td>
      <td><sub>4M → <b>6–9M</b> RAM (0 VRAM)</sub></td>
      <td><sub>20/20 + 7/7 100% byte-identical (<code>.aln</code> &amp; <code>.dnd</code>, 1t=16t)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/emboss-align-fast/README.md">emboss-align-fast</a></b><br><sub>EMBOSS 6.6.0.0 · <a href="https://emboss.sourceforge.net/">Code</a> · <a href="https://doi.org/10.1016/S0168-9525(00)02024-2">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-37-157x.svg" alt="37-157x"><br><sub>needle/water vs EMBOSS 6.6 (RTX A5000)</sub></td>
      <td><sub>121.1s → <b>0.77s</b> (water 1 × 27,546)</sub></td>
      <td><sub>19M → <b>203M</b> RAM + 4.0G VRAM</sub></td>
      <td><sub>Byte-identical reports</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-15-300x.svg" alt="15-300x"><br><sub>1 thr 15-36x · 16 thr 52-300x · v0.2.0: 1.33× water / 1.23× needle (16t) vs v0.1.0</sub></td>
      <td><sub>129.2s → <b>0.43s</b> (water 1 × 27,546, 16 thr)</sub></td>
      <td><sub>19M → <b>158M</b> RAM (0 VRAM)</sub></td>
      <td><sub>Byte-identical reports</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/fasttree-fast/README.md">fasttree-fast</a></b><br><sub>FastTree v2.1.8 · <a href="http://www.microbesonline.org/fasttree/">Code</a> · <a href="https://doi.org/10.1371/journal.pone.0009490">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-3-16x.svg" alt="3.16x"><br><sub>vs FastTreeMP-16 (RTX A5000)</sub></td>
      <td><sub>23.9 min → <b>7.6 min</b> (14.6k × 860, 16 thr)</sub></td>
      <td><sub>622M → <b>762M</b> RAM + 286M VRAM</sub></td>
      <td><sub>Identical tree</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-1-7-4-1x.svg" alt="1.7-4.1x"><br><sub>v0.3.0: 1.56× JC 16t · 1.32× GTR+G 16t · 1.23× LG 16t (−49% spin) vs v0.2.0</sub></td>
      <td><sub>41.2s → <b>10.2s</b> (380 × 1887, 16 thr)</sub></td>
      <td><sub>75M → <b>81M</b> RAM (0 VRAM)</sub></td>
      <td><sub>Identical tree</sub></td>
    </tr>
  </tbody>
</table>

</details>

### Profiles and coevolution

[HH-suite](tools/hhsuite-fast/README.md) · [HMMER](tools/hmmer-fast/README.md) · [jackhmmer](tools/jackhmmer-fast/README.md) · [phmmer](tools/phmmer-fast/README.md) · [hmmbuild](tools/hmmbuild-fast/README.md) · [nhmmer](tools/nhmmer-fast/README.md) · [PLMC](tools/plmc-cuda/README.md) · [GEMME](tools/gemme-fast/README.md) · [CCMpred](tools/ccmpred-fast/README.md)

<details>
<summary>Benchmarks · Profiles and coevolution</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><b><a href="tools/hhsuite-fast/README.md">hhsuite-fast</a></b><br><sub>HH-suite 3.3.0 (v0.3.0) · <a href="https://github.com/soedinglab/hh-suite">Code</a> · <a href="https://doi.org/10.1186/s12859-019-3019-7">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-5-6-4x.svg" alt="2.5-6.4x"><br><sub>10.8× <code>hhblits -n 2</code> · 7.79× <code>hhsearch</code> (16t, v0.3.0: 1.57× / 1.33× 1t vs v0.2.0)</sub></td>
      <td><sub>2.31s → <b>0.30s</b> (<code>hhsearch</code> 16t) · 4.36s → <b>0.41s</b> (<code>hhblits</code> 16t)</sub></td>
      <td><sub>673M → <b>66M</b> (−10×, 0 VRAM)</sub></td>
      <td><sub>100% byte-exact <code>.hhr</code> + <code>-oa3m</code></sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-4-4-1x.svg" alt="2.4-4.1x"><br><sub>4.1× RTX 5090 <code>hhblits</code> · 2.4–3.3× A5000 6k DB (<code>--device cuda</code>)</sub></td>
      <td><sub>26.9s → <b>11.2s</b> (6k <code>hhsearch</code>) · 33.4s → <b>10.1s</b></sub></td>
      <td><sub>1127M → <b>264M</b> + <b>0.21–0.65G</b> VRAM</sub></td>
      <td><sub>CPU=CU13=CU12=stock 3.3.0 exact</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/hmmer-fast/README.md">hmmer-fast</a></b><br><sub>HMMER 3.4 · <a href="https://github.com/EddyRivasLab/hmmer">Code</a> · <a href="https://doi.org/10.1371/journal.pcbi.1002195">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-23-8-143x.svg" alt="23.8-143x"><br><sub>hmmsearch 23.8–39× · hmmscan 88–143× (L40 / A5000, 16 thr)</sub></td>
      <td><sub>1272s → <b>31.1s</b> L40 / <b>53.4s</b> A5000 · 720s → <b>4.3–8.2s</b> scan</sub></td>
      <td><sub>1159M → <b>748M</b> RAM + 0.25–0.90G VRAM</sub></td>
      <td><sub>CUDA 13 == CUDA 12 == CPU exact (34/34 verified)</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-25-7-162x.svg" alt="25.7-162x"><br><sub>hmmsearch 25.7× · hmmscan 162× (EPYC AVX2, 16 thr)</sub></td>
      <td><sub>1215s → <b>47.3s</b> search · 789s → <b>4.87s</b> scan (16 thr)</sub></td>
      <td><sub>978M → <b>380M</b> search · <b>120M</b> scan (0 VRAM)</sub></td>
      <td><sub>15/15 files identical · 0 diff lines full-size</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/jackhmmer-fast/README.md">jackhmmer-fast</a></b><br><sub>HMMER 3.4 (<code>phmmer</code>/<code>jackhmmer</code>) · <a href="https://github.com/EddyRivasLab/hmmer">Code</a> · <a href="https://doi.org/10.1371/journal.pcbi.1002195">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-4-7-6-9x.svg" alt="4.7-6.9x"><br><sub>6.85× <code>phmmer</code> (5.26–5.63× 16t) · 4.66–5.78× <code>jackhmmer -N 3</code> (575k Swiss-Prot) · v0.2.0: 2.43× <code>phmmer</code> 575k / 1.90× <code>-N 3</code> (16t) vs v0.1.0</sub></td>
      <td><sub>23.2s → <b>3.39–4.12s</b> (<code>phmmer</code>) · 82.3s → <b>14.2s</b> (<code>-N 3</code>)</sub></td>
      <td><sub>186–405M → <b>387–509M</b> RAM (0 VRAM)</sub></td>
      <td><sub>31,307/31,307 exact <code>phmmer</code> · 98.95% <code>-N 3</code></sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-3-4-9-1x.svg" alt="3.4-9.1x"><br><sub>9.09× <code>phmmer</code> L40 vs same-node stock (3.95× vs CPU) · L4/A5000 verified</sub></td>
      <td><sub>59.1s → <b>6.50s</b> (L40 <code>phmmer</code>) · <b>25.9s</b> (<code>-N 3</code>)</sub></td>
      <td><sub><b>0.35–0.74G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>CPU=CU13=CU12 exact (14/14 configs)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/phmmer-fast/README.md">phmmer-fast</a></b><br><sub>HMMER 3.4 (<code>phmmer</code> / <code>nhmmscan</code> / <code>hmmfetch</code> / <code>hmmstat</code> / <code>makehmmerdb</code>) · <a href="http://hmmer.org/">Code</a> · <a href="https://doi.org/10.1371/journal.pcbi.1002195">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-4-0-46-7x.svg" alt="4.0-46.7x"><br><sub>46.7× <code>phmmer</code> (16t, <code>null2</code>) · 17.4× 1t · 4.0× <code>nhmmscan</code> · v0.3.0</sub></td>
      <td><sub>11.20s → <b>0.24s</b> (<code>phmmer</code>) · 0.20s → <b>0.05s</b></sub></td>
      <td><sub>28.7M → <b>6.0M</b> RAM (0 VRAM)</sub></td>
      <td><sub>FP -99.3% (19 vs 29 stk) · r=0.99970 · rec=100%</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-0-1-0-3x.svg" alt="0.1-0.3x"><br><sub>0.34× <code>phmmer</code> · 0.07× <code>nhmmscan</code> vs 1t (init bound, CPU default)</sub></td>
      <td><sub>0.35s → <b>1.03s</b> (A5000)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256==CPU</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/hmmbuild-fast/README.md">hmmbuild-fast</a></b><br><sub>HMMER 3.4 (<code>hmmbuild</code> / <code>hmmalign</code> / <code>hmmemit</code>) · <a href="http://hmmer.org/">Code</a> · <a href="https://doi.org/10.1371/journal.pcbi.1002195">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-5-2-29-9x.svg" alt="5.2-29.9x"><br><sub>29.9× <code>hmmalign</code> 16t (5.17× 1t) · 11.4× build · 8.17× <code>multi_50</code></sub></td>
      <td><sub>2.38s → <b>0.08s</b> (16t) · <b>0.46s</b> (1t)</sub></td>
      <td><sub>8M → <b>3M</b> RAM (0 VRAM)</sub></td>
      <td><sub><code>hmmsearch</code> r=0.999487 (199/199, 20/20)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-0-4-4-7x.svg" alt="0.4-4.7x"><br><sub>4.7× <code>multi_50</code> vs 1t (A5000, ctx-init bound)</sub></td>
      <td><sub>4.46s → <b>0.94s</b> (A5000)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256==CPU</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/nhmmer-fast/README.md">nhmmer-fast</a></b><br><sub>HMMER 3.4 (<code>nhmmer</code>/<code>hmmbuild</code>/<code>hmmalign</code>) · <a href="https://github.com/EddyRivasLab/hmmer">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btt403">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-3-3-10-6x.svg" alt="3.3-10.6x"><br><sub>10.55× <code>hmmalign</code> DNA · 5.79× prot · 5.10× <code>hmmbuild</code> 1t · 3.33× <code>nhmmer</code> (16t) · v0.2.0: 1.21× 5-FASTA (16t) · 1.10× <code>hmmbuild</code> (8t) vs v0.1.0</sub></td>
      <td><sub>1.16s → <b>0.11s</b> (<code>hmmalign</code>) · 6.19s → <b>1.86s</b> (<code>nhmmer</code>)</sub></td>
      <td><sub>70–190M RAM (bidir <code>.hmm</code>, 0 VRAM)</sub></td>
      <td><sub>100% recall (r=0.9998) · 2,000/2,000 exact cols</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-5-5-15-6x.svg" alt="5.5-15.6x"><br><sub>15.55× <code>nhmmer</code> L40 vs 1t stock (4.4–6.0× vs same-node CPU on L40/L4/A5000)</sub></td>
      <td><sub>60.4s → <b>3.88s</b> (40 HMM × 37.9 Mbp L40)</sub></td>
      <td><sub><b>0.34G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>CPU=CU13=CU12 exact (exact minus strand)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/plmc-cuda/README.md">plmc-cuda</a></b><br><sub>PLMC <code>1a9a1e9</code> · <a href="https://github.com/debbiemarkslab/plmc">Code</a> · <a href="https://www.nature.com/articles/nbt.3769">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-321-491x.svg" alt="321-491x"><br><sub>1 thr · 67–102× (16 thr)</sub></td>
      <td><sub>178s / 37.1s → <b>0.55s</b> (FP64)</sub></td>
      <td><sub>0 → <b>0.5–2.0G</b> VRAM</sub></td>
      <td><sub>159/159, byte-exact</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-29-49x.svg" alt="29-49x"><br><sub>1 thr · 6.1–10.3× (16 thr) · v0.2.0: 1.14× FP64 (1t) · 1.09× (8t) · 1.08× (16t) vs v0.1.0</sub></td>
      <td><sub>178s / 37.1s → <b>6.08s</b> (64 thr)</sub></td>
      <td><sub>n/r → <b>0.25–2G</b> RAM (0 VRAM)</sub></td>
      <td><sub>159/159, exact FP64</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/gemme-fast/README.md">gemme-fast</a></b><br><sub>GEMME (2019) · <a href="http://www.lcqb.upmc.fr/GEMME/">Code</a> · <a href="https://doi.org/10.1093/molbev/msz179">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-15-8-127x-gpu.svg" alt="15.8-127x GPU"><br><sub>vs R · CUDA init bound</sub></td>
      <td><sub>10.7s / 91.6s → <b>0.68s / 0.72s</b> (14.8k / 236k seq)</sub></td>
      <td><sub>373M / 3.8G → <b>107M / 164M</b> RAM · 8–121 MiB VRAM</sub></td>
      <td><sub>GPU == CPU byte-identical</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-370-405x.svg" alt="370-405x"><br><sub>vs R (32 thr) · v0.2.0: 2.11× 236k (16t; stats 4.29×) · 1.52× 14.8k (16t) vs v0.1.0</sub></td>
      <td><sub>10.7s / 91.6s → <b>0.029s / 0.226s</b></sub></td>
      <td><sub>373M / 3.8G → <b>5.5M / 63M</b> RAM</sub></td>
      <td><sub>max_abs 5.0e-14 vs R (FP64)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/ccmpred-fast/README.md">ccmpred-fast</a></b><br><sub>CCMpred (v0.2.0) · <a href="https://github.com/soedinglab/CCMpred">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btu500">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-13-9-19-2x.svg" alt="13.9-19.2x"><br><sub>19.2× <code>1atzA</code> · 17.4× <code>1b70</code> · +1.36× 150×1500 / +1.23× 200×2000 (v0.2)</sub></td>
      <td><sub>40.4s → <b>2.32s</b> (<code>1b70</code>) · 9.22s → <b>0.48s</b> (<code>1atzA</code>)</sub></td>
      <td><sub>1.1G → <b>908M</b> RAM (0 VRAM, zero <code>libncurses5</code>)</sub></td>
      <td><sub>r=0.996–0.99995 · L/5=100% (<code>1atzA</code>/<code>dhfr</code>)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-21-0-30-3x.svg" alt="21.0-30.3x"><br><sub>30.3× vs CPU · <b>2.2–3.4× vs stock GPU</b> (A5000/L40/A40)</sub></td>
      <td><sub>36.7s CPU / 2.63s GPU → <b>1.21s</b> (A5000) · 6.28s → <b>1.87s</b> (L40)</sub></td>
      <td><sub><b>0.07–0.86G</b> VRAM (<code>-d 0</code> / <code>--device gpu</code>)</sub></td>
      <td><sub>GPU vs CPU r=1.000000 · A5000=L40=A40 exact</sub></td>
    </tr>
  </tbody>
</table>

</details>

### Nucleotide search and BLAST databases

[TBLASTN / BLASTX](tools/tblastn-fast/README.md) · [TBLASTX](tools/tblastx-fast/README.md) · [BLASTN](tools/blastn-fast/README.md) · [makeblastdb](tools/makeblastdb-fast/README.md) · [BLAST masking](tools/blastmask-fast/README.md) · [WindowMasker](tools/windowmasker-fast/README.md) · [BLAST formatting](tools/blastfmt-fast/README.md)

<details>
<summary>Benchmarks · Nucleotide search and BLAST databases</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><b><a href="tools/tblastn-fast/README.md">tblastn-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>tblastn</code>/<code>blastx</code>) · <a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1186/1471-2105-10-421">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-4-4-5x.svg" alt="2.4-4.5x"><br><sub>4.53× <code>tblastn</code> (500q × 37.9M) · 3.70× <code>blastx</code> 50k · 2.41× 575k (16t, default CPU) · v0.2.0: <code>blastx</code> 8t s3 1.49× / tot 1.06× vs v0.1.0</sub></td>
      <td><sub>21.3s → <b>4.69s</b> (<code>tblastn</code>) · 27.8s → <b>7.53s</b> (<code>blastx</code>)</sub></td>
      <td><sub>0.20G → <b>0.28G</b> RAM (0 VRAM)</sub></td>
      <td><sub>98.5–99.6% recall · r=0.996–0.998 · 100% frame</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-4-2-7-0x.svg" alt="4.2-7.0x"><br><sub>7.0× <code>blastx</code> 575k E2E (27–33× S1+2) · 4.2× <code>tblastn</code> 500q (L40/L4/A5000)</sub></td>
      <td><sub>210.3s → <b>30.0s</b> (575k L40) · 21.3s → <b>5.04s</b> (L4)</sub></td>
      <td><sub><b>0.72–1.09G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>CPU=CU13=CU12 exact (13/13 configs)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/tblastx-fast/README.md">tblastx-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>tblastx</code> 6-frame vs 6-frame) · <a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1186/1471-2105-10-421">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-5-3-3x.svg" alt="2.5-3.3x"><br><sub>3.32× <code>q50×s2000</code> · 2.85× <code>-seg no</code> · 2.46× 38Mb genome (16t, default CPU) · v0.2.0: 1.12× <code>s2000</code> (1t) · 1.10× <code>s4000</code> (8t) vs v0.1.0</sub></td>
      <td><sub>1.03s → <b>0.31s</b> (<code>s2000</code>) · 10.45s → <b>4.24s</b> (38Mb)</sub></td>
      <td><sub>17.4M → <b>5.1M</b> RAM (−3.4×, 0 VRAM)</sub></td>
      <td><sub>100.00% pair rec (r=0.9994–1.0) · v4/v5 DB</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-5-4-9-4x.svg" alt="5.4-9.4x"><br><sub>9.37× L40 · 8.48× A5000 vs 1t (<b>1.88× vs 16t</b> on 38Mb genome)</sub></td>
      <td><sub>21.46s 1t / 4.31s 16t → <b>2.29s</b> (L40) · <b>2.53s</b> (A5000)</sub></td>
      <td><sub><b>0.23–0.45G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>12-way CPU=L40=A5000 CU13=CU12 exact</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/blastn-fast/README.md">blastn-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>blastn</code>/<code>megablast</code>) · <a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1089/10665270050081478">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-1-6-2x.svg" alt="2.1-6.2x"><br><sub>6.16× <code>blastn-short</code> · 4.35× <code>blastn</code> · 3.89× <code>megablast</code> · 2.09× <code>dc-megablast</code> (16t) · v0.2.0: 2.06× <code>megablast</code> · 1.71× <code>dc-megablast</code> · 1.47× short (16t) vs v0.1.0</sub></td>
      <td><sub>11.2s → <b>1.81s</b> (short) · 5.22s → <b>1.20s</b> (<code>blastn</code>)</sub></td>
      <td><sub>40M → <b>30M</b> (short) · 180M <code>blastn</code> (0 VRAM)</sub></td>
      <td><sub>99.92–100% recall · r=0.999+ · 100% strand</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-6-6-21-4x.svg" alt="6.6-21.4x"><br><sub>21.4× <code>blastn-short</code> E2E (L4; 31–63× S1+2 across all 4 tasks)</sub></td>
      <td><sub>11.2s → <b>0.52s</b> (L4 short) · 0.02–0.22s S1+2</sub></td>
      <td><sub><b>0.24–0.54G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>CPU=CU13=CU12 exact (all 4 tasks)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/makeblastdb-fast/README.md">makeblastdb-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>makeblastdb</code> &amp; <code>blastdbcmd</code>) · <a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1186/1471-2105-10-421">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-11-3-31-4x.svg" alt="11.3-31.4x"><br><sub>31.4× <code>blastdbcmd</code> 200k · 24.2× <code>-entry all</code> · 17.5× <code>makeblastdb</code> 575k (16t) · v0.2.0: 1.57× default (1t) · 1.23× <code>-parse_seqids</code> / 200k (16t) vs v0.1.0</sub></td>
      <td><sub>11.04s → <b>0.63s</b> (575k) · 5.34s → <b>0.17s</b> (200k)</sub></td>
      <td><sub>0 VRAM (AVX-512 / AVX2)</sub></td>
      <td><sub>100.00% BIT-EXACT <code>.phr/.psq</code>/ISAM · stock <code>blastp/n</code> <code>diff=0</code></sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-8-3-10-9x.svg" alt="8.3-10.9x"><br><sub>10.9× A5000 / 8.5× L40 575k · 9.7× <code>-parse_seqids</code> · 8.3× <code>blastdbcmd</code></sub></td>
      <td><sub>11.04s → <b>1.01s</b> (A5000) · 9.93s → <b>1.20s</b> (A5000)</sub></td>
      <td><sub><b>0.67–0.89G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100.00% BIT-EXACT CPU=L40=A5000 CU13=CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/blastmask-fast/README.md">blastmask-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>segmasker</code> &amp; <code>dustmasker</code>) · <a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1089/cmb.2006.13.1028">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-26-0-50-8x.svg" alt="26.0-50.8x"><br><sub>36.7× <code>segmasker</code> 575k SwissProt (50.8× <code>-w 15</code>) · 26.0× <code>dustmasker</code> 111M (16t) · v0.2.0: 4.65× chr dust (16t) · 1.94× dust FA (16t) vs v0.1.0</sub></td>
      <td><sub>55.35s → <b>1.51s</b> (575k) · 16.64s → <b>0.64s</b> (111M)</sub></td>
      <td><sub>Pure CPU (0 VRAM)</sub></td>
      <td><sub>100.00% BYTE-EXACT (<code>diff=0</code>) vs BLAST+ 2.9.0</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-16-6-30-2x.svg" alt="16.6-30.2x"><br><sub>30.2× A5000 <code>segmasker</code> 575k · 18.0× L40 / 16.6× A5000 <code>dustmasker</code> 111M</sub></td>
      <td><sub>55.35s → <b>1.83s</b> (A5000) · 16.64s → <b>1.00s</b> (A5000)</sub></td>
      <td><sub><b>0.44–1.31G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100.00% BYTE-EXACT Stock=CPU=CU13=CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/windowmasker-fast/README.md">windowmasker-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>windowmasker</code>) · <a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/bti774">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-34-1-74-8x.svg" alt="34.1-74.8x"><br><sub>74.8× Pass 2 · 52.4× Pass 1 · 49.6× <code>-dust</code> (111M, 16t, default CPU) · v0.2.0: 1.52× L=10 (−61% RSS) · 1.28× L=12 (−22% RSS) vs v0.1.0</sub></td>
      <td><sub>41.90s → <b>0.56s</b> (Pass 2) · 41.89s → <b>0.80s</b> (Pass 1)</sub></td>
      <td><sub>0 VRAM (AVX-512 / AVX2)</sub></td>
      <td><sub>100.00% BYTE-EXACT (<code>diff=0</code>) · 5 genomes + bidir</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-35-8-54-4x.svg" alt="35.8-54.4x"><br><sub>54.4× A5000 Pass 1 (beats 16t CPU!) · 39.1× L40 Pass 1 · 36.1× L40 Pass 2</sub></td>
      <td><sub>41.89s → <b>0.77s</b> (A5000) · 41.90s → <b>1.16s</b> (L40)</sub></td>
      <td><sub><b>0.58G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100.00% BYTE-EXACT Stock=CPU=CU13=CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/blastfmt-fast/README.md">blastfmt-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>convert2blastmask</code> &amp; <code>blast_formatter</code>) · <a href="https://blast.ncbi.nlm.nih.gov/">Code</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-15-5-53-7x.svg" alt="15.5-53.7x"><br><sub>53.7× <code>sp100k</code> ASN.1 · 30.0× DNA 50M · 16.0× <code>blast_formatter</code> (v0.2.0)</sub></td>
      <td><sub>1.61s → <b>0.03s</b> (<code>sp100k</code>) · 0.32s → <b>0.02s</b> (<code>bf</code>)</sub></td>
      <td><sub>176M → <b>84M</b> XML (−2.1×, 0 VRAM)</sub></td>
      <td><sub>100% BYTE-EXACT (fixed <code>0xA7</code> BER tag)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-0-3-0-6x-init-bound.svg" alt="0.3-0.6x init-bound"><br><sub>bit-exact opt-in (CUDA init bound on 0.13s 111M)</sub></td>
      <td><sub>1.41s → <b>2.19s</b> (A5000)</sub></td>
      <td><sub>CUDA 13/12 (CPU default faster)</sub></td>
      <td><sub>100% SHA-256 CPU=L40=A5000 CU13=CU12</sub></td>
    </tr>
  </tbody>
</table>

</details>

### Metagenomics and gene prediction

[Prodigal](tools/prodigal-fast/README.md) · [Kaiju](tools/kaiju-fast/README.md) · [Kraken 2](tools/kraken2-fast/README.md) · [MetaBAT 2](tools/metabat2-fast/README.md) · [Mash](tools/mash-fast/README.md) · [FastANI](tools/fastani-fast/README.md)

<details>
<summary>Benchmarks · Metagenomics and gene prediction</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><b><a href="tools/prodigal-fast/README.md">prodigal-fast</a></b><br><sub>Prodigal v2.6.3 (v0.3.0) · <a href="https://github.com/hyattpd/Prodigal">Code</a> · <a href="https://doi.org/10.1186/1471-2105-11-119">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-146-302x.svg" alt="146-302x"><br><sub>meta mode vs Prodigal 2.6.3 (RTX A5000)</sub></td>
      <td><sub>5853s → <b>19.4s</b> (679 Mbp, 16 thr)</sub></td>
      <td><sub>65M → <b>4.6G</b> RAM + 2.2G VRAM</sub></td>
      <td><sub>md5 = upstream</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-701x.svg" alt="6-701x"><br><sub>meta 399× (16t) · v0.3.0: 1.75× single 1t (−27% RSS) / 1.18× meta vs v0.2.0</sub></td>
      <td><sub>4847s → <b>6.91s</b> (679 Mbp meta, 64 thr)</sub></td>
      <td><sub>58M → <b>1.9G</b> RAM (0 VRAM)</sub></td>
      <td><sub>Identical gbk/faa/fna</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/kaiju-fast/README.md">kaiju-fast</a></b><br><sub>Kaiju (8 tools, v0.3.0) · <a href="https://github.com/bioinformatics-centre/kaiju">Code</a> · <a href="https://doi.org/10.1038/ncomms11257">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-2-24-9x.svg" alt="6.2-24.9x"><br><sub>v0.3.0: 1.37× PE <code>.gz</code> 16t · 1.28× SE Greedy 1t · −48–54% RSS vs v0.2.0</sub></td>
      <td><sub>4.39s → <b>0.63s</b> (PE Greedy, 16t) · 3.02s → <b>0.38s</b> (report)</sub></td>
      <td><sub>412M → <b>17.2M</b> (−24× report, 0 VRAM)</sub></td>
      <td><sub>100% byte-exact (23/23 verified · bidir <code>.fmi</code>)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/kraken2-fast/README.md">kraken2-fast</a></b><br><sub>Kraken 2 v2.0.9-beta (v0.3.0) · <a href="https://github.com/DerrickWood/kraken2">Code</a> · <a href="https://doi.org/10.1186/s13059-019-1891-0">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-3-7-8-8x.svg" alt="3.7-8.8x"><br><sub>vs Kraken 2 wall (RTX A5000)</sub></td>
      <td><sub>35.25s → <b>4.12s</b> (16M reads, 4 thr)</sub></td>
      <td><sub>8.13G → <b>1.30G</b> RAM + 8.3G VRAM</sub></td>
      <td><sub>Byte-identical output</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-3-9-11-1x.svg" alt="3.9-11.1x"><br><sub>vs Kraken 2 wall · v0.3.0: 1.52× SE 1t / 1.36× PE 8t / 1.33× PE 16t (−16% RSS) vs v0.2.0</sub></td>
      <td><sub>6.89s → <b>0.62s</b> (4M reads, 32 thr)</sub></td>
      <td><sub>8.70G → <b>8.20G</b> RAM (0 VRAM)</sub></td>
      <td><sub>Byte-identical output</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/metabat2-fast/README.md">metabat2-fast</a></b><br><sub>MetaBAT 2 v2.11.2 (metagenomic contig binning) · <a href="https://bitbucket.org/berkeleylab/metabat">Code</a> · <a href="https://doi.org/10.7717/peerj.7359">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-43-0-65-8x.svg" alt="43.0-65.8x"><br><sub>43.7× 25k contigs (16t) · 43.0× 10k (16t) · 65.8× (1t, default CPU) · v0.2.0: 1.61× gz / 1.60× TNF (8t) · 1.40× (16t) vs v0.1.0</sub></td>
      <td><sub>130.5s → <b>2.83s</b> (25k 16t) · 32.9s → <b>0.77s</b> (10k 16t)</sub></td>
      <td><sub>589 KB bin (0 VRAM)</sub></td>
      <td><sub>100% purity &amp; completeness (ARI=1.000)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-56-2-63-4x.svg" alt="56.2-63.4x"><br><sub>63.4× L40 · 58.0× A5000 (25k contigs / 626M pairs; k-NN 0.49s)</sub></td>
      <td><sub>130.5s → <b>2.06s</b> (L40) · <b>2.25s</b> (A5000)</sub></td>
      <td><sub><b>~0.11G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>10-way CPU=CU13=CU12 byte-exact</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/mash-fast/README.md">mash-fast</a></b><br><sub>Mash v2.1 (v0.2.0) · <a href="https://github.com/marbl/Mash">Code</a> · <a href="https://doi.org/10.1186/s13059-016-0997-x">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-5-3-13-8x.svg" alt="5.3-13.8x"><br><sub>13.8× <code>dist</code> · 5.3–7.2× <code>sketch</code> · +1.07–1.19× vs v0.1</sub></td>
      <td><sub>3.33s → <b>0.24s</b> (1M <code>dist</code>, 16t) · 12.3s → <b>0.24s</b> (250M <code>sketch</code>)</sub></td>
      <td><sub>24.5M → <b>6.0M</b> <code>screen</code> (0 VRAM)</sub></td>
      <td><sub>100% byte-exact · bidirectional <code>.msh</code> interop</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/fastani-fast/README.md">fastani-fast</a></b><br><sub>FastANI v1.33 (v0.2.0) · <a href="https://github.com/ParBLiSS/FastANI">Code</a> · <a href="https://doi.org/10.1038/s41467-018-07641-9">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-7-5-81-3x.svg" alt="7.5-81.3x"><br><sub>12.5× 16×16 · +1.18–1.38× vs v0.1 (sketch 1.62×)</sub></td>
      <td><sub>7.40s → <b>0.59s</b> (16×16, 16t) · 48.0s → <b>6.44s</b> (1t)</sub></td>
      <td><sub>548M → <b>247M</b> RAM (−55%, 0 VRAM)</sub></td>
      <td><sub>156/156 exact pairs (mean |ΔANI| 0.020%, 1t=16t)</sub></td>
    </tr>
  </tbody>
</table>

</details>

### RNA structure and annotation

[Infernal](tools/infernal-fast/README.md) · [ViennaRNA](tools/viennarna-fast/README.md) · [tRNAscan-SE](tools/trnascan-fast/README.md)

<details>
<summary>Benchmarks · RNA structure and annotation</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/infernal-fast/README.md">infernal-fast</a></b><br><sub>Infernal 1.1.2 · <a href="https://github.com/EddyRivasLab/infernal">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btt509">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-1-3-10-0x.svg" alt="1.3-10.0x"><br><sub>6.83× <code>--rfam</code> · 6.00× <code>minifam</code> · 2.29× <code>cmscan</code> (16t, v0.3.0: 0.11→<b>0.06s</b> <code>--rfam</code>, −20–29% RSS vs v0.2.0)</sub></td>
      <td><sub>0.41s → <b>0.06s</b> (<code>--rfam</code>) · 0.72s → <b>0.12s</b> (<code>minifam</code>)</sub></td>
      <td><sub>264M → <b>82M</b> RAM (−69%, 0 VRAM)</sub></td>
      <td><sub>100% sig · tRNA 39.9b <code>--rfam</code> OK · 1t=16t</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/viennarna-fast/README.md">viennarna-fast</a></b><br><sub>ViennaRNA 2.5.1 (v0.2.0) · <a href="https://www.tbi.univie.ac.at/RNA/">Code</a> · <a href="https://doi.org/10.1186/1748-7188-6-26">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-4-0-61-5x.svg" alt="4.0-61.5x"><br><sub>61.5× MFE · 32.4× <code>-p</code> · +1.30× long MFE 16t (v0.2)</sub></td>
      <td><sub>24.0s → <b>0.39s</b> (500 MFE) · 6.21s → <b>1.51s</b> (2k, 16t)</sub></td>
      <td><sub>10M → <b>65M</b> RAM (836 KB bin, 0 VRAM)</sub></td>
      <td><sub>100% 0.00 kcal/mol (2,000 MFE + 1,400 eval)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-4-3-40-6x.svg" alt="4.3-40.6x"><br><sub>40.6× vs 1t (500 MFE) · 4.34× vs 16t (2k, L40; verified on 5 GPU archs)</sub></td>
      <td><sub>24.0s → <b>0.59s</b> (L40) · 6.21s → <b>1.43s</b> (2k L40)</sub></td>
      <td><sub><b>≤0.75G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>CPU=CU13=CU12 exact across 5 GPU archs</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/trnascan-fast/README.md">trnascan-fast</a></b><br><sub>tRNAscan-SE (v0.2.0) · <a href="http://lowelab.ucsc.edu/tRNAscan-SE/">Code</a> · <a href="https://doi.org/10.1093/nar/25.5.955">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-121-3-528-0x.svg" alt="121.3-528.0x"><br><sub>528.0× <i>E. coli</i> · +2.82× <code>-E</code> / +2.77× <code>-G</code> · −48% RSS (v0.2)</sub></td>
      <td><sub>26.4s → <b>0.05s</b> (<i>E. coli</i>) · 10.4s → <b>0.02s</b> (<i>Aquifex</i>)</sub></td>
      <td><sub>9M → <b>5M</b> RAM (zero Perl, 0 VRAM)</sub></td>
      <td><sub>99.61% recall (100% non-Undet) · 61/61 introns · 0 bp med</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-18-5-24-1x.svg" alt="18.5-24.1x"><br><sub>24.1× L40 · 18.5× A5000 (94.1 Mbp metagenome; 21.9 ms Stage-1 GPU scan)</sub></td>
      <td><sub>~237s → <b>9.85s</b> (L40) · <b>12.8s</b> (A5000)</sub></td>
      <td><sub>254–256M RSS (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100% byte-exact CPU=L40=A5000 CU13=CU12</sub></td>
    </tr>
  </tbody>
</table>

</details>

### Sequence files and genome analysis

[SeqKit](tools/seqkit-fast/README.md) · [seqtk](tools/seqtk-fast/README.md) · [ufasta](tools/ufasta-fast/README.md) · [BEDTools](tools/bedtools-fast/README.md) · [GCTA](tools/gcta-fast/README.md)

<details>
<summary>Benchmarks · Sequence files and genome analysis</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/seqkit-fast/README.md">seqkit-fast</a></b><br><sub>SeqKit v2.8.0 (16 tools, v0.3.0) · <a href="https://github.com/shenwei356/seqkit">Code</a> · <a href="https://doi.org/10.1002/imt2.191">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-4-8-37-8x.svg" alt="4.8-37.8x"><br><sub>157× <code>translate</code> · 45.7× <code>rmdup</code> · 43.0× <code>grep</code> (v0.3.0: 2.90× <code>sort</code>, 2.67× <code>stats</code> 16t vs v0.2.0)</sub></td>
      <td><sub>15.8s → <b>0.42s</b> (<code>translate</code>) · 3.71s → <b>0.24s</b> (<code>grep -s</code>)</sub></td>
      <td><sub>114M → <b>6.0M</b> (<code>grep -s</code>, −19×) · 50M → <b>6M</b> (1t, 0 VRAM)</sub></td>
      <td><sub>100% byte-exact <code>cmp</code> (64/67 verified, 1t=16t)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/seqtk-fast/README.md">seqtk-fast</a></b><br><sub>seqtk 1.1 (v0.2.0) · <a href="https://github.com/lh3/seqtk">Code</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-10-3-63-0x.svg" alt="10.3-63.0x"><br><sub>63× <code>comp</code> (+1.33× v0.2) · 17.7× <code>fqchk</code> · 15.3× <code>seq -r</code></sub></td>
      <td><sub>3.03s → <b>0.048s</b> (1M <code>comp</code>) · 0.78s → <b>0.051s</b> (<code>seq -r</code>)</sub></td>
      <td><sub>2M → <b>5–34M</b> RAM (0 VRAM)</sub></td>
      <td><sub>48/48 exact MD5 across all 17 subcommands (1t=16t)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/ufasta-fast/README.md">ufasta-fast</a></b><br><sub>ufasta 0.0.3 (14 cmds) · <a href="https://github.com/gmarcais/ufasta">Code</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-1-5-6-2x.svg" alt="1.5-6.2x"><br><sub>6.22× <code>rc</code> · 5.41× <code>n50 -a</code> (16t) · 2.06× <code>sort</code> · 1.67× <code>hsort</code> · v0.2.0: 5.59× <code>format</code> · 3.11× <code>sizes</code> · 2.60× <code>one</code> (16t) vs v0.1.0</sub></td>
      <td><sub>0.25s → <b>0.04s</b> (<code>rc</code>) · 0.09s → <b>0.02s</b> (<code>n50</code>)</sub></td>
      <td><sub>102M → <b>102M</b> RAM (0 VRAM)</sub></td>
      <td><sub>107/107 + 7/7 98 MiB byte-exact SHA-256</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/bedtools-fast/README.md">bedtools-fast</a></b><br><sub>BEDTools v2.31.1 · <a href="https://github.com/arq5x/bedtools2">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btq033">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-7-4-97-8x.svg" alt="7.4-97.8x"><br><sub>246× <code>genomecov</code> · 36.9× <code>merge</code> · 36.0× <code>coverage</code> (v0.3.0: 1.50× <code>cov/sub</code> 1t · 1.47× <code>sort</code> 8t vs v0.2.0)</sub></td>
      <td><sub>2.00s → <b>0.051s</b> (<code>coverage</code>) · 1.58s → <b>0.041s</b> (<code>merge</code>)</sub></td>
      <td><sub>183M → <b>83M</b> <code>coverage</code> · 88M <code>intersect</code> (0 VRAM)</sub></td>
      <td><sub>10/10 480k + 69/69 exact MD5 (1t=16t)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/gcta-fast/README.md">gcta-fast</a></b><br><sub>GCTA v1.93.2 beta (<code>--make-grm</code> / <code>--pca</code> / <code>--mlma</code>) · <a href="https://yanglab.westlake.edu.cn/software/gcta/">Code</a> · <a href="https://doi.org/10.1016/j.ajhg.2010.11.011">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-1-2-35-0x.svg" alt="1.2-35.0x"><br><sub>35.0× GRM <code>c2k</code> · 18.7× <code>c1k</code> · 9.2×/5.3× <code>--pca</code> · 2.56× <code>--mlma</code></sub></td>
      <td><sub>112.51s → <b>3.21s</b> (<code>c2k</code>) · 0.48s → <b>0.09s</b> (PCA)</sub></td>
      <td><sub><b>101M</b> RAM (0 VRAM)</sub></td>
      <td><sub>GRM diff=0.0 · PCA diff=0.0 · MLMA r=1.0000</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-16-7-23-1x.svg" alt="16.7-23.1x"><br><sub>23.1× CU12 · 19.4× CU13 (A5000 FP64 <code>c2k</code>)</sub></td>
      <td><sub>112.51s → <b>4.88s</b> (CU12) · <b>5.79s</b> (CU13)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256==CPU</sub></td>
    </tr>
  </tbody>
</table>

</details>

### Read processing and mapping

[fastp](tools/fastp-fast/README.md) · [BBDuk](tools/bbduk-fast/README.md) · [BWA-MEM](tools/bwamem-fast/README.md) · [Bowtie 2](tools/bowtie2-fast/README.md) · [SNAP](tools/snap-fast/README.md) · [SAMtools](tools/samtools-fast/README.md) · [BamTools](tools/bamtools-fast/README.md)

<details>
<summary>Benchmarks · Read processing and mapping</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/fastp-fast/README.md">fastp-fast</a></b><br><sub>fastp v0.23.1 · <a href="https://github.com/OpenGene/fastp">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/bty560">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-3-8-18-4x.svg" alt="3.8-18.4x"><br><sub>8.88× PE 1t · 6.87× PE 16t · 2.21× PE <code>.gz</code> · v0.3.0: −8–32% RSS, 1.07–1.09× user CPU vs v0.2.0</sub></td>
      <td><sub>7.01s → <b>1.02s</b> (1t) · 1.86s → <b>0.32s</b> (16t)</sub></td>
      <td><sub>1.65G → <b>6.3M</b> (1t) · 291M → <b>184M</b> <code>.gz</code> (−37%)</sub></td>
      <td><sub>100% exact SHA-256 · both-failed <code>--failed_out</code></sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/bbduk-fast/README.md">bbduk-fast</a></b><br><sub>BBTools BBDuk 38.94 · <a href="https://sourceforge.net/projects/bbmap/">Code</a> · <a href="https://doi.org/10.1371/journal.pone.0185056">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-3-6-5-2x.svg" alt="3.6-5.2x"><br><sub>5.2× 1M PE adapt+qtrim (16t; 8–22× on 30k) · 4.7× PhiX · v0.2.0: −13.5% PhiX / −7.3% PE CPU (8t) · −22% qtrim RSS vs v0.1.0</sub></td>
      <td><sub>3.43s → <b>0.66s</b> (1M PE, 16t) · 11.2s → <b>2.39s</b> (PhiX, 1t)</sub></td>
      <td><sub>711M → <b>115M</b> (−6.2×) · 367M → <b>5M</b> (1t, −73×)</sub></td>
      <td><sub>100% byte-exact <code>cmp</code> (23/23 verified, 1t=16t)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/bwamem-fast/README.md">bwamem-fast</a></b><br><sub>BWA 0.7.17-r1188 · <a href="https://github.com/lh3/bwa">Code</a> · <a href="https://arxiv.org/abs/1303.3997">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-2-2-3x.svg" alt="2.2-2.3x"><br><sub>vs <code>bwa mem</code> 16 thr · GPU seeding (A5000)</sub></td>
      <td><sub>44.7s → <b>19.8s</b> (500k PE pairs, GRCh38, A5000)</sub></td>
      <td><sub>6.30G → <b>6.99G</b> RAM + 8.0G VRAM</sub></td>
      <td><sub>999,958/999,958 SAM records identical</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-5-2-7x.svg" alt="2.5-2.7x"><br><sub>5.95× SE · 4.66× PE (16t, 10Mb) · 1.94× <code>index</code> · CPU default · v0.3.0: 1.18× PE (1t/8t/16t) · 1.17× SE vs v0.2.0</sub></td>
      <td><sub>5.24s → <b>0.88s</b> (SE) · 7.87s → <b>1.69s</b> (PE)</sub></td>
      <td><sub>153M → <b>148M</b> SE · 187M → <b>179M</b> PE (0 VRAM)</sub></td>
      <td><sub>100% byte-identical SAM + 5/5 index files</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/bowtie2-fast/README.md">bowtie2-fast</a></b><br><sub>Bowtie 2 v2.4.2 · <a href="https://github.com/BenLangmead/bowtie2">Code</a> · <a href="https://doi.org/10.1038/nmeth.1923">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-5-4-11-3x.svg" alt="5.4-11.3x"><br><sub>6.53× <code>build</code> (2.43× v0.1) · 6.09× PE 1t · 4.05× SE 1t · v0.3.0: 1.17× local / 1.10× PE (8t) · −24% PE RSS vs v0.2.0</sub></td>
      <td><sub>2.18s → <b>0.33s</b> (<code>build</code> 16t) · 45.9s → <b>7.53s</b> (PE 1t)</sub></td>
      <td><sub>143M → <b>57M</b> PE (0 VRAM)</sub></td>
      <td><sub>99.97–100% map% · bit-exact vs v0.1.0</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/snap-fast/README.md">snap-fast</a></b><br><sub>SNAP v1.0beta.17 · <a href="https://github.com/amplab/snap">Code</a> · <a href="https://arxiv.org/abs/1111.5572">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-0-2-7x.svg" alt="2.0-2.7x"><br><sub>2.65× SE 16t (1.98× 1t) · 2.41× PE 1t · 2.31× PE 16t</sub></td>
      <td><sub>0.28s → <b>0.10s</b> (SE) · 0.38s → <b>0.17s</b> (PE)</sub></td>
      <td><sub>192M → <b>88M</b> RAM (0 VRAM)</sub></td>
      <td><sub>100.00% SE/PE mapped · acc@5bp=100.00%</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-1-1x.svg" alt="1.1x"><br><sub>1.05× vs CPU 16t (A5000, 100k SE)</sub></td>
      <td><sub>1.75s → <b>1.67s</b> (A5000)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256==CPU</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/samtools-fast/README.md">samtools-fast</a></b><br><sub>samtools 1.7 · <a href="https://github.com/samtools/samtools">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btp352">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-5-2-15-9x.svg" alt="5.2-15.9x"><br><sub>55.0× <code>faidx</code> · 15.8× <code>depth</code> · 1.71× <code>index</code> · 1.46× <code>fastq</code> · v0.3.0: 1.45× <code>depth</code> (8t) / 1.42× (16t) · 1.20× <code>index</code> (16t) vs v0.2.0</sub></td>
      <td><sub>0.55s → <b>0.01s</b> (<code>faidx</code>) · 4.43s → <b>0.28s</b> (<code>depth</code>)</sub></td>
      <td><sub>166M → <b>37M</b> <code>view -b</code> (−4.5×) · <b>6M</b> <code>faidx</code> (0 VRAM)</sub></td>
      <td><sub>100% byte-exact · <code>quickcheck</code> + <code>--simd</code></sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/bamtools-fast/README.md">bamtools-fast</a></b><br><sub>BamTools v2.3.0 · <a href="https://github.com/pezmaster31/bamtools">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btr174">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-1-3-67-3x.svg" alt="1.3-67.3x"><br><sub>67.3× <code>cov</code> · 17.7× <code>sort</code> · 16.9× <code>filter</code> · 6.6× <code>stats</code> (1.3× 1t)</sub></td>
      <td><sub>11.44s → <b>0.17s</b> · 0.66s → <b>0.10s</b></sub></td>
      <td><sub>4M → <b>2M</b> (1t) / <b>8M</b> (16t, 0 VRAM)</sub></td>
      <td><sub>100% BYTE-EXACT (stats/count/fa/fq/sam/filter)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-0-5-0-8x.svg" alt="0.5-0.8x"><br><sub>0.54× stats · 0.81× filter vs CPU (A5000, CPU default)</sub></td>
      <td><sub>0.91s → <b>1.70s</b> · 1.78s → <b>2.20s</b></sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% BYTE-EXACT==CPU</sub></td>
    </tr>
  </tbody>
</table>

</details>

### Assembly and RNA-seq

[ABySS](tools/abyss-fast/README.md) · [Canu](tools/canu-fast/README.md) · [SGA](tools/sga-fast/README.md) · [kallisto](tools/kallisto-fast/README.md) · [Cuffdiff](tools/cuffdiff-fast/README.md)

<details>
<summary>Benchmarks · Assembly and RNA-seq</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><b><a href="tools/abyss-fast/README.md">abyss-fast</a></b><br><sub>ABySS v1.5.2 (<code>ABYSS</code>) · <a href="https://github.com/bcgsc/abyss">Code</a> · <a href="https://doi.org/10.1101/gr.089532.108">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-7-4-8-3x.svg" alt="7.4-8.3x"><br><sub>8.34× <code>ecoli_pe500k</code> · 7.71× <code>ecoli_se1m</code> · 8.12× <code>shovill_pe50k</code></sub></td>
      <td><sub>79.53s → <b>9.53s</b> · 33.73s → <b>4.16s</b></sub></td>
      <td><sub>642M → <b>387M</b> RAM (-40% vs stk, 0 VRAM)</sub></td>
      <td><sub>J=0.9769 P=0.9974 · N50 19005==stock</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-8-3-2x.svg" alt="2.8-3.2x"><br><sub>3.16× L40 CU13 · 3.11× A5000 CU12 (<code>ecoli_pe500k</code>)</sub></td>
      <td><sub>103.72s → <b>32.82s</b> (L40) · <b>33.32s</b> (A5000)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256 CPU=L40 CU13=A5000 CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/canu-fast/README.md">canu-fast</a></b><br><sub>Canu v1.4 · <a href="https://github.com/marbl/canu">Code</a> · <a href="https://doi.org/10.1101/gr.215087.116">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-15-1-23-2x.svg" alt="15.1-23.2x"><br><sub>23.2× 16t / 15.1× 8t (<code>pb500k</code>, 0.001% est. err)</sub></td>
      <td><sub>283.17s → <b>12.22s</b> (16t) · <b>18.79s</b> (8t)</sub></td>
      <td><sub>2.01G → <b>457M</b> RAM (0 VRAM)</sub></td>
      <td><sub>5 ctgs 510k · k21 J=0.9975 · corr 0.943</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-5-0x.svg" alt="5.0x"><br><sub>5.0× vs stock (A5000, overlap 1.33×; slower than EPYC CPU)</sub></td>
      <td><sub>283.17s → <b>56.23s</b> (ovl <b>2.39s</b>)</sub></td>
      <td><sub><b>207M</b> VRAM (<code>--device cuda</code>)</sub></td>
      <td><sub>Identical metrics vs CPU</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/sga-fast/README.md">sga-fast</a></b><br><sub>SGA v0.10.13 · <a href="https://github.com/jts/sga">Code</a> · <a href="https://doi.org/10.1101/gr.126953.111">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-1-3-13-4x.svg" alt="1.3-13.4x"><br><sub>13.36× <code>overlap</code> · 2.40× <code>assemble -t 16</code> · 5.19× e2e 16t (3.51× 1t)</sub></td>
      <td><sub>10.42s → <b>2.01s</b> (16t) · 32.94s → <b>9.37s</b> (1t)</sub></td>
      <td><sub>220M → <b>94M</b> RAM (0 VRAM)</sub></td>
      <td><sub>1 contig 199.8k vs 199.9k · k31 J=0.9993</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-0-8-1-0x.svg" alt="0.8-1.0x"><br><sub>0.87× vs 16t (200k overlap; IO/gzip bound)</sub></td>
      <td><sub>1.61s → <b>1.84s</b> (CU12) · <b>1.95s</b> (CU13)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256 edges==CPU</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/kallisto-fast/README.md">kallisto-fast</a></b><br><sub>kallisto v0.43.0 (v0.2.0) · <a href="https://github.com/pachterlab/kallisto">Code</a> · <a href="https://doi.org/10.1038/nbt.3519">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-5-5-9-9x.svg" alt="5.5-9.9x"><br><sub>9.9× SE · 6.7× PE · +1.44× SE / +1.32× PE 16t (v0.2)</sub></td>
      <td><sub>1.73s → <b>0.26s</b> (500k PE) · 25.7s → <b>3.89s</b> (<code>index</code>)</sub></td>
      <td><sub>548M → <b>269M</b> RAM (−51%, 0 VRAM)</sub></td>
      <td><sub>100% pseudoaligned (r=0.9999998, 1t=16t)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/cuffdiff-fast/README.md">cuffdiff-fast</a></b><br><sub>Cufflinks v2.2.1 (<code>cuffdiff</code> / <code>cuffquant</code> / <code>cuffnorm</code>) · <a href="https://github.com/cole-trapnell-lab/cufflinks">Code</a> · <a href="https://doi.org/10.1038/nbt.2450">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-174-2182x.svg" alt="174-2182x"><br><sub>295.8× 16t / 58.3× 1t (2M PE) · 124.9× <code>-b</code> · 2182× <code>.cxb</code> · v0.2.0</sub></td>
      <td><sub>117.43s → <b>0.40s</b> (16t) · 141.96s → <b>1.14s</b> (<code>-b</code>)</sub></td>
      <td><sub>227.5M → <b>211.4M</b> RAM (0 VRAM)</sub></td>
      <td><sub>Gene AUC=1.0000 · Iso 0.9716&gt;0.9669 · bit-exact</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-16-8-65-3x.svg" alt="16.8-65.3x"><br><sub>65.3× CU13 · 16.8× CU12 (A5000, ctx-init bound)</sub></td>
      <td><sub>109.11s → <b>1.67s</b> (CU13) · <b>6.49s</b> (CU12)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256==CPU</sub></td>
    </tr>
  </tbody>
</table>

</details>

## Python runners

These Python and PyTorch runners use upstream checkpoints. Follow the setup instructions for each runner.

**Enzyme kinetics and function**

[CatPred](tools/catpred-fast/README.md) · [ProteInferTorch](tools/proteinfertorch-fast/README.md) · [UniZyme](tools/unizyme-fast/README.md)

**Protein properties and expression**

[NetSolP](tools/netsolp-fast/README.md) · [EpHod](tools/ephod-fast/README.md) · [MonoYield](tools/monoyield-fast/README.md) · [Seq2Topt](tools/seq2topt-fast/README.md) · [CANYA](tools/canya-fast/README.md)

**Membrane proteins and localization**

[TMbed](tools/tmbed-fast/README.md) · [Light Attention](tools/light-attention-fast/README.md)

<details>
<summary>Python benchmarks and hardware notes</summary>

<sub>Pure-Python/PyTorch drop-in accelerators that reuse existing upstream model checkpoints without modifying upstream installs. All 10 tools now support hardened multithreaded <code>--cpu --threads N</code> fallback (zero CUDA errors, mixed-length CPU token-budget tuning, safe FP32/AMX-BF16 dispatch, 30/30 unit tests).</sub>

> **Why are speedups lower here (`1.5–7.2×`) than in the native Rust/CUDA table (`10–1,000×`)?**
> - **Frozen GPU-bound PLM GEMMs:** 8 of these 10 tools already ran their dominant compute in cuBLAS/cuDNN on GPU (`ESMC-6B`, `ProtT5-XL`, `ESM-2 650M`, `ESM-1v 650M`, `ESM-2 8M`, `ProteInfer` ResNet-V2). Staying in PyTorch cannot beat tensor-core GEMMs by 100×; the wins come from plumbing, `mmap`/safetensors load (up to `16×` faster startup), length-sorted token budgets, SDPA/FlashAttention, and native `catapro-fast` ProtT5 embeddings (`2.1–3.0×` cold / `9×` cached).
> - **Why `netsolp-fast` is the `>300×` outlier:** Upstream `NetSolP-1.0` shipped quantized ONNX graphs with 264 `DynamicQuantizeLinear`/`MatMulInteger` ops that fell back to CPU on ORT CUDA with `--TOKS_PER_BATCH 1`; decoding into batched PyTorch GPU SDPA eliminated that CPU-fallback cliff.
> - **Python + checkpoint load floor:** On 100–300 sequences, Python/PyTorch/RDKit import and weight load take `1.0–6.0 s` (`20–55%` of total wall time), bounding end-to-end speedup.
> - **CPU fallback vs L40/L4 GPU:** Lightweight CNN/small-PLM models (`seq2topt`, `proteinfertorch`, `canya`) run practically on CPU (`3–5×` slower than GPU, `9–19 seq/s`); 650M–1.2B PLMs run `20–68×` slower on 16-core AVX2 CPU (`0.4–0.7 seq/s`); `monoyield-fast` (`ESMC-6B × 5 folds`) is memory-bandwidth bound on CPU (`103–179×` slower, `27.3G` RAM).

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup / vs GPU</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><b><a href="tools/netsolp-fast/README.md">netsolp-fast</a></b><br><sub>NetSolP-1.0 <code>805f48d</code> · BSD-3 · <a href="https://github.com/tvinet/NetSolP-1.0">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btab801">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-gt-300x.svg" alt="&gt;300x"><br><sub>vs ONNX CPU-fallback (L4)</sub></td>
      <td><sub><b>10.55s</b> warm · 18.9s cold (300p, L4)</sub></td>
      <td><sub><b>2.4G</b> VRAM</sub></td>
      <td><sub>Exact distilled ESM-1b</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/neutral-67-9x-slower-vs-l4.svg" alt="67.9x slower vs L4"><br><sub>37.9× vs L4 cold · 16t AVX2 (no L40 receipt)</sub></td>
      <td><sub><b>47.76s</b> (20p, 2.39s/seq · 2.14× faster than prior CPU)</sub></td>
      <td><sub><b>4.2G</b> RAM (0 VRAM)</sub></td>
      <td><sub>6.3e-3 sol vs ORT INT8</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/catpred-fast/README.md">catpred-fast</a></b><br><sub>CatPred v1.0.0+71 <code>b314a28</code> · MIT · <a href="https://github.com/maranasgroup/CatPred">Code</a> · <a href="https://www.nature.com/articles/s41467-025-57215-9">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-1-6-7-2x.svg" alt="1.6-7.2x"><br><sub>L4</sub></td>
      <td><sub><b>18.96s</b> warm (L4, 250–300p)</sub></td>
      <td><sub><b>1.82G</b> VRAM (100p)</sub></td>
      <td><sub>Exact length-grouped</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/neutral-approx-31x-slower-vs-l4.svg" alt="~31x slower vs L4"><br><sub>28–34× vs L4 warm · 16t AVX2 (no L40 receipt)</sub></td>
      <td><sub><b>42.89s</b> (20p, 2.14s/seq · 1.56× faster than prior CPU)</sub></td>
      <td><sub><b>3.7G</b> RAM (0 VRAM)</sub></td>
      <td><sub>Exact FP32 (≤2.4e-6)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/proteinfertorch-fast/README.md">proteinfertorch-fast</a></b><br><sub>ProteInferTorch v1.0.0+19 <code>e0fcf83</code> · Apache-2.0 · <a href="https://github.com/samirchar/proteinfertorch">Code</a> · <a href="https://doi.org/10.7554/eLife.80942">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-3-5x.svg" alt="3-5x"><br><sub>16× startup (24.3→1.5s) · L40 / L4</sub></td>
      <td><sub><b>5.30s</b> (L40, 250p) · <b>5.13s</b> (L4)</sub></td>
      <td><sub><b>0.76G</b> VRAM</sub></td>
      <td><sub>Bit-exact (0.00e+00)</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/neutral-5-0x-slower-vs-l40.svg" alt="5.0x slower vs L40"><br><sub>8.3× inf vs L40 · 16t AVX2 (9.42 seq/s)</sub></td>
      <td><sub><b>10.62s</b> (100p, 106ms/seq)</sub></td>
      <td><sub><b>2.0G</b> RAM (0 VRAM)</sub></td>
      <td><sub>Exact FP32 (≤3.3e-6, 100% EC)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/ephod-fast/README.md">ephod-fast</a></b><br><sub>EpHod v1.0 <code>3afd4bc</code> · MIT · <a href="https://github.com/beckham-lab/EpHod">Code</a> · <a href="https://doi.org/10.1038/s42256-025-01026-6">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-5-3-5x.svg" alt="2.5-3.5x"><br><sub>5.1–10× mmap load · L40 / L4</sub></td>
      <td><sub><b>10.8s</b> (L40, 250p) · <b>12.75s</b> (L4, 300p)</sub></td>
      <td><sub><b>3.89G</b> VRAM</sub></td>
      <td><sub>Exact ESM-1v + RLAT</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/neutral-34-6x-slower-vs-l40.svg" alt="34.6x slower vs L40"><br><sub>57× inf vs L40 · 16t AVX2 (0.67 seq/s)</sub></td>
      <td><sub><b>29.88s</b> (20p, 1.49s/seq · 1.87× faster than prior CPU)</sub></td>
      <td><sub><b>4.3G</b> RAM (0 VRAM)</sub></td>
      <td><sub>Exact FP32 (max 2.2e-4 vs GPU)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/monoyield-fast/README.md">monoyield-fast</a></b><br><sub>monoyield-predictor v0.1.0 <code>35d0c15</code> · Apache-2.0* · <a href="https://github.com/tsubo-lab/monoyield-predictor">Code</a> · <a href="https://www.biorxiv.org/content/10.64898/2026.11.02.763507v1">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-72x.svg" alt="2.72x"><br><sub>RTX 5090 · 1.22× L4</sub></td>
      <td><sub>101.85s → <b>37.41s</b> (5090) · <b>65.16s</b> (L4, 100p)</sub></td>
      <td><sub>13.64G → <b>13.63G</b> VRAM</sub></td>
      <td><sub>Exact 0.000000 (2,400 rows)</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/neutral-103x-slower-vs-l4.svg" alt="103x slower vs L4"><br><sub>179× vs 5090 · 16t AVX2 (6B×5f BW-bound)</sub></td>
      <td><sub><b>267.6s</b> (4p, 66.9s/seq)</sub></td>
      <td><sub><b>27.3G</b> RAM (0 VRAM)</sub></td>
      <td><sub>Exact FP32 (4/4 finite)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/tmbed-fast/README.md">tmbed-fast</a></b><br><sub>TMbed v1.0.2 <code>8cee893</code> · Apache-2.0 · <a href="https://github.com/BernhoferM/TMbed">Code</a> · <a href="https://doi.org/10.1186/s12859-022-04873-x">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-3-0x.svg" alt="3.0x"><br><sub>native ProtT5 · 1.49× Flex (L4)</sub></td>
      <td><sub>74.21s → <b>~24.5s</b> (13.4s cached, 250p, L4)</sub></td>
      <td><sub>9.24G → <b>3.67G</b> VRAM</sub></td>
      <td><sub>250/250 exact</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/neutral-19-8x-slower-vs-l4.svg" alt="19.8x slower vs L4"><br><sub>3.0× faster than PyTorch CPU · 16t AVX2</sub></td>
      <td><sub><b>38.85s</b> (20p via native ProtT5; head 0.16s)</sub></td>
      <td><sub><b>8.3G</b> RAM (0 VRAM)</sub></td>
      <td><sub>4/4 class &amp; seg exact vs GPU</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/light-attention-fast/README.md">light-attention-fast</a></b><br><sub>Light Attention <code>ab4079f7</code> · MIT+Apache-2 · <a href="https://github.com/HannesStark/protein-localization">Code</a> · <a href="https://doi.org/10.1093/bioadv/vbab035">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-9x.svg" alt="2.9x"><br><sub>9× cached · 1.55× Flex (L4)</sub></td>
      <td><sub>48.58s → <b>~16.5s</b> (5.37s cached, 250p, L4)</sub></td>
      <td><sub>11.12G → <b>3.67G</b> VRAM</sub></td>
      <td><sub>250/250 class · r=0.99999995</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/neutral-27-9x-slower-vs-l4.svg" alt="27.9x slower vs L4"><br><sub>uncached native ProtT5 · 16t AVX2</sub></td>
      <td><sub><b>36.89s</b> (20p, 1.84s/seq)</sub></td>
      <td><sub><b>8.3G</b> RAM (0 VRAM)</sub></td>
      <td><sub>4/4 class exact (≤6.0e-5 vs GPU)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/unizyme-fast/README.md">unizyme-fast</a></b><br><sub>UniZyme <code>fd21477</code> + DSSP 2.0.4 · MIT+BSL+Apache · <a href="https://github.com/ZouJoelin/UniZyme">Code</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-13x.svg" alt="2.13x"><br><sub>vs Flex · GPU DSSP 2.0.4 (L4)</sub></td>
      <td><sub>32.39s → <b>15.18s</b> (12.4s cached, 25 PDB, L4)</sub></td>
      <td><sub>4.24G → <b>3.16G</b> head VRAM</sub></td>
      <td><sub>r ≥ 0.99999977 · tm 0.013°C</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/neutral-approx-4-12x-slower-vs-l4.svg" alt="~4-12x slower vs L4"><br><sub>4.0× on 177aa PDBs (~8–12× at 440aa) · 16t</sub></td>
      <td><sub><b>21.79s</b> (9 PDB, 177aa mean)</sub></td>
      <td><sub><b>~8G</b> RAM (0 VRAM)</sub></td>
      <td><sub>pH ≤6.8e-5, Tm ≤1.3e-4</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/seq2topt-fast/README.md">seq2topt-fast</a></b><br><sub>Seq2Topt v1.0.0+11 <code>4753678</code> · GPL-3.0 · <a href="https://github.com/SizheQiu/Seq2Topt">Code</a> · <a href="https://doi.org/10.1093/bib/bbaf114">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-1-5-2-6x.svg" alt="1.5-2.6x"><br><sub>L4</sub></td>
      <td><sub><b>5.5–6.0s</b> (300p, 2.0s inf, L4)</sub></td>
      <td><sub><b>0.43G</b> VRAM</sub></td>
      <td><sub>Exact masked parity</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/neutral-3-0x-slower-vs-l4.svg" alt="3.0x slower vs L4"><br><sub>4.2× inf vs L4 · 16t AVX2 (17.5 seq/s)</sub></td>
      <td><sub><b>5.71s</b> (100p, 57.1ms/seq)</sub></td>
      <td><sub><b>0.76G</b> RAM (0 VRAM)</sub></td>
      <td><sub>Exact FP32 (≤1.4e-5)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/canya-fast/README.md">canya-fast</a></b><br><sub>CANYA v0.0.3 <code>3a1efce</code> · MIT · <a href="https://github.com/lehner-lab/canya">Code</a> · <a href="https://www.biorxiv.org/content/10.1101/2024.07.13.603366v2">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><sub>N/A (CPU TF 2.6)</sub></td>
      <td><sub>—</sub></td>
      <td><sub>—</sub></td>
      <td><sub>—</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-3-1x.svg" alt="3.1x"><br><sub>vs upstream CPU (4c) · 19.4 seq/s (16t)</sub></td>
      <td><sub>28s → <b>9s</b> (250p, 4c) · <b>5.15s</b> (100p, 16t)</sub></td>
      <td><sub><b>436–449M</b> RSS (0 VRAM)</sub></td>
      <td><sub>Bit-exact (0.00e+00)</sub></td>
    </tr>
  </tbody>
</table>

<sub>*Note on <code>monoyield-fast</code>: code is Apache-2.0 (no weights distributed); user-supplied ESMC-6B weights carry EvolutionaryScale's Cambrian Open License (non-commercial). L40 receipts exist for <code>proteinfertorch-fast</code> and <code>ephod-fast</code>; the other GPU rows cite existing L4 / RTX 5090 receipts explicitly.</sub>

</details>

## Additional tools

These tools remain available by name and in full builds. Use `fastbio list --all` to see the full CLI registry or `bash install.sh --list-all` to see every installable tool.

<details>
<summary>Show 40 additional tools</summary>

**Protein interfaces and surfaces**

[JET2](tools/jet2-fast/README.md) · [GrASP](tools/grasp-fast/README.md) · [MSMS](tools/msms-fast/README.md)

<details>
<summary>Benchmarks · Protein interfaces and surfaces</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/jet2-fast/README.md">jet2-fast</a></b><br><sub>JET2 (2015) · <a href="http://www.lcqb.upmc.fr/JET2/">Code</a> · <a href="https://doi.org/10.1371/journal.pcbi.1004580">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2738-5166x.svg" alt="2738-5166x"><br><sub>vs Java JET2+MUSCLE v3 (8 thr) · v0.2.0: 1.96× 2k / 1.90× 10k (1t) · 1.86× (8t) vs v0.1.0</sub></td>
      <td><sub>124–155s → <b>0.03–0.05s</b></sub></td>
      <td><sub>858–963M → <b>8–11M</b> RAM</sub></td>
      <td><sub>GEMME Sp 0.995–0.998 (OXDA 0.958, DMS+)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/grasp-fast/README.md">grasp-fast</a></b><br><sub>GrASP <code>0a01251</code> · <a href="https://github.com/tiwarylab/GrASP">Code</a> · <a href="https://pubs.acs.org/doi/10.1021/acs.jcim.3c01698">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-140x-e2e.svg" alt="140x e2e"><br><sub>392× GNN</sub></td>
      <td><sub>88.1s → <b>0.63s</b> (5 PDB)</sub></td>
      <td><sub>n/r → <b>0.11G</b> VRAM (108M)</sub></td>
      <td><sub>r = 1.0000, 5/5</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-80-7x.svg" alt="80.7x"><br><sub>4 thr · 72.3× (1 thr) · v0.2.0: 1.72× (8t, −60% RSS) · 1.68× (16t, −72% RSS) vs v0.1.0</sub></td>
      <td><sub>88.1s → <b>1.09s</b> (4 thr)</sub></td>
      <td><sub>n/r → <b>&lt;256M</b> RAM (0 VRAM)</sub></td>
      <td><sub>r = 1.0000, 5/5</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/msms-fast/README.md">msms-fast</a></b><br><sub>MSMS v2.6.1 (v0.2.0) · <a href="https://ccsb.scripps.edu/msms/">Code</a> · <a href="https://doi.org/10.1002/(SICI)1097-0282(199603)38:3%3C305::AID-BIP4%3E3.0.CO;2-Y">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-8-8-9x.svg" alt="6.8-8.9x"><br><sub>8.9× <code>7ua3A</code> · +4.5× dense 3.5k 1t · +1.6× 32.7k <code>ases</code> (v0.2)</sub></td>
      <td><sub>5.98s → <b>0.67s</b> (<code>d=1.0</code>) · 7.86s → <b>1.16s</b> (<code>d=3.0</code>)</sub></td>
      <td><sub>157M RAM (0 VRAM; fixes <code>1tim</code> +4πR² bug)</sub></td>
      <td><sub>SAS 0.000% · SES +0.03% (<code>1crn</code>) · 0.023 Å dist</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-3-4-3-9x.svg" alt="3.4-3.9x"><br><sub>3.9× A5000 · 3.4× L40 (<code>7ua3A</code> 35.6k atoms, CUDA 13/12)</sub></td>
      <td><sub>5.98s → <b>1.54s</b> (A5000) · <b>1.74s</b> (L40)</sub></td>
      <td><sub><b>43–74M</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>24/24 CPU=L40=A5000 CU13=CU12 exact</sub></td>
    </tr>
  </tbody>
</table>

</details>

**Alignments, clustering and trees**

[trimAl](tools/trimal-fast/README.md) · [MCL](tools/mcl-fast/README.md) · [Newick Utilities](tools/newick-utils-fast/README.md) · [PHYLIP](tools/phylip-fast/README.md) · [FastME](tools/fastme-fast/README.md) · [IQ-TREE](tools/iqtree-fast/README.md) · [RAxML](tools/raxml-fast/README.md) · [DIALIGN-T](tools/dialignt-fast/README.md)

<details>
<summary>Benchmarks · Alignments, clustering and trees</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/trimal-fast/README.md">trimal-fast</a></b><br><sub>trimAl v1.4.rev15 (v0.2.0) · <a href="https://github.com/inab/trimal">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btp348">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-17-411x.svg" alt="17-411x"><br><sub>105–170× <code>-automated1</code> · +2.59× vs v0.1 (<code>colsim</code> 4.3×)</sub></td>
      <td><sub>16.1s → <b>0.11s</b> (hemo4188) · 6.52s → <b>0.038s</b> (long1000)</sub></td>
      <td><sub>138M → <b>67M</b> RAM (0 VRAM)</sub></td>
      <td><sub>100% MD5 byte-identical (12 fmts, 1t=16t)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/mcl-fast/README.md">mcl-fast</a></b><br><sub>MCL 14-137 (v0.2.0) · <a href="https://micans.org/mcl/">Code</a> · <a href="https://doi.org/10.1137/040608635">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-8-7-16-3x.svg" alt="8.7-16.3x"><br><sub>16.3× 100k/3M · +1.50× 5k 1t · +1.14× 50k 16t (v0.2)</sub></td>
      <td><sub>20.4s → <b>1.25s</b> (100k/3M) · 11.2s → <b>0.81s</b> (50k/1.5M)</sub></td>
      <td><sub>466M → <b>573M</b> RAM (0 VRAM)</sub></td>
      <td><sub>16/16 + 50k exact (ARI 1.000) · 100k ARI 0.99996</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/newick-utils-fast/README.md">newick-utils-fast</a></b><br><sub>Newick Utilities 1.6 (12 tools) · <a href="https://github.com/tjunier/newick_utils">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btq243">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-21-6-2156x.svg" alt="21.6-2156x"><br><sub>2,156× <code>nw_distance -mm</code> (1k; &gt;4,700× 2k) · 22–28× bootstrap (16t) · v0.2.0: 2.39× 2k <code>-mm</code> (1t, −52% RSS) · 1.92× 1k×2k <code>-mrn</code> vs v0.1.0</sub></td>
      <td><sub>75.1s → <b>0.035s</b> (1k <code>-mm</code>) · 5.19s → <b>0.195s</b> (1k×2k <code>reroot</code>)</sub></td>
      <td><sub>94M → <b>15M</b> (100k, −6.2×) · 39M → <b>4M</b> (<code>stats</code>, 0 VRAM)</sub></td>
      <td><sub>60/60 100% byte-exact <code>cmp</code> (1t=16t)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/phylip-fast/README.md">phylip-fast</a></b><br><sub>PHYLIP 3.697 (5 tools, v0.2.0) · <a href="https://phylipweb.github.io/phylip/">Code</a> · <a href="https://doi.org/10.1111/j.1096-0031.1989.tb00562.x">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-13-2-1590x.svg" alt="13.2-1590x"><br><sub>1,590× <code>protdist</code> · +1.46× / −14.6× RSS <code>seqboot</code> (v0.2)</sub></td>
      <td><sub>421.5s → <b>0.265s</b> (<code>protdist</code>) · 46.8s → <b>0.072s</b> (<code>dnadist</code>)</sub></td>
      <td><sub>30M → <b>7M</b> (<code>dnadist</code>, −4.3×) · 4–158M (0 VRAM)</sub></td>
      <td><sub>67/67 verified (RF=0 · ≤2e-6 · 1t=16t)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/fastme-fast/README.md">fastme-fast</a></b><br><sub>FastME 2.1.5 (v0.2.0) · <a href="https://gite.lirmm.fr/atgc/FastME">Code</a> · <a href="https://doi.org/10.1093/molbev/msv150">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-15-4-gt-652x.svg" alt="15.4-&gt;652x"><br><sub>&gt;652× DNA boot · +3.34× NNI · +1.76× 2k BioNJ (v0.2)</sub></td>
      <td><sub>&gt;360s → <b>0.55s</b> (100× boot) · 32.3s → <b>0.61s</b> (2k <code>BioNJ</code>)</sub></td>
      <td><sub>49M → <b>4.7M</b> (−10.4× prot) · 373M → <b>126M</b> (2k, 0 VRAM)</sub></td>
      <td><sub>RF=0 · 13/13 DNA 0.00e+00 · 1t=16t</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/iqtree-fast/README.md">iqtree-fast</a></b><br><sub>IQ-TREE 1.6.2 (v0.2.0) · <a href="https://github.com/iqtree/iqtree2">Code</a> · <a href="https://doi.org/10.1093/molbev/msaa015">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-5-23-2x.svg" alt="6.5-23.2x"><br><sub>23.2× vs 1t / 6.5× vs 16t · +1.26–2.08× vs v0.1</sub></td>
      <td><sub>198.4s → <b>8.55s</b> (1t) · 42.5s → <b>6.56s</b> (16t)</sub></td>
      <td><sub>54M → <b>50M</b> (0 VRAM)</sub></td>
      <td><sub>11/11 DNA+AA exact <code>lnL</code> · RF=0</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-13-7-112-8x.svg" alt="13.7-112.8x"><br><sub>112.8× vs 1t / 24.1× vs 16t A5000 (64×/13.7× L40) · 16.2× <code>200×5000 -te</code></sub></td>
      <td><sub>198.4s → <b>1.76s</b> (A5000 ML) · 21.7s → <b>1.34s</b> (L40)</sub></td>
      <td><sub>539M → <b>182M</b> + <b>0.23–0.70G</b> VRAM</sub></td>
      <td><sub>CU13=CU12=L40=A5000 (0.00e+00 ΔlnL)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/raxml-fast/README.md">raxml-fast</a></b><br><sub>RAxML 8.2.12 (v0.2.0) · <a href="https://github.com/stamatak/standard-RAxML">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btu033">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-14-8-27-1x.svg" alt="14.8-27.1x"><br><sub>25.5–27.1× <code>-f a</code> AA · 23.4× DNA · +1.20× DNA 16t (v0.2)</sub></td>
      <td><sub>242.0s → <b>9.50s</b> (AA <code>-f a</code>) · 86.4s → <b>5.84s</b> (<code>-f d</code>)</sub></td>
      <td><sub>Pure CPU (0 VRAM)</sub></td>
      <td><sub>8/8 <code>-f e</code> models |ΔlnL|≤0.0014 · RF=0 · r≥0.99995</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-39-6-64-0x.svg" alt="39.6-64.0x"><br><sub>64.0× H100 <code>-f a</code> AA N=100 · 39.6× H100 <code>-f d</code> AA (L40/A5000/A40/RTX 5090 verified)</sub></td>
      <td><sub>242.0s → <b>3.78s</b> (H100 <code>-f a</code>) · 86.4s → <b>2.18s</b> (<code>-f d</code>)</sub></td>
      <td><sub><b>0.28–1.54G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>12-way CPU=CU13=CU12 byte-exact</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/dialignt-fast/README.md">dialignt-fast</a></b><br><sub>DIALIGN-T v0.2.2 (segment-based protein &amp; DNA <code>-D</code> MSA) · <a href="https://dialign-tx.gobics.de/">Code</a> · <a href="https://doi.org/10.1186/1748-7188-3-6">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-71-7-107-5x.svg" alt="71.7-107.5x"><br><sub>107.5× <code>dna_50</code> · 86.9× <code>dna_100</code> · 79.8× <code>dhfr_50</code> · 71.7× <code>dhfr_200</code> (16t, default CPU) · v0.2.0: 1.50× prot S1 (1t–16t) · 1.51× prot_200 (8t) vs v0.1.0</sub></td>
      <td><sub>11.82s → <b>0.11s</b> (<code>dna_50</code>) · 51.98s → <b>0.73s</b> (<code>dhfr_200</code>)</sub></td>
      <td><sub>11M → <b>8M</b> RAM (0 VRAM)</sub></td>
      <td><sub>SP 0.97–1.02× (beats stock 7/9) · 96–98% F1</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-24-9-34-0x.svg" alt="24.9-34.0x"><br><sub>34.0× A5000 · 27.5× L40 (<code>dna_100</code>) · 24.9× A5000 (<code>dhfr_200</code>)</sub></td>
      <td><sub>33.28s → <b>0.98s</b> (A5000) · 51.98s → <b>2.09s</b> (<code>dhfr_200</code>)</sub></td>
      <td><sub><b>0.30–0.53G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>36/36 GPU=CPU 100% bit-exact</sub></td>
    </tr>
  </tbody>
</table>

</details>

**Read quality and merging**

[Cutadapt](tools/cutadapt-fast/README.md) · [Trimmomatic](tools/trimmomatic-fast/README.md) · [FastQC](tools/fastqc-fast/README.md) · [BBMerge](tools/bbmerge-fast/README.md) · [PEAR](tools/pear-fast/README.md)

<details>
<summary>Benchmarks · Read quality and merging</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/cutadapt-fast/README.md">cutadapt-fast</a></b><br><sub>Cutadapt 3.1 · <a href="https://github.com/marcelm/cutadapt">Code</a> · <a href="https://doi.org/10.14806/ej.17.1.200">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-7-0-90-2x.svg" alt="7.0-90.2x"><br><sub>10.3× PE 16t · 7.49× SE 1t · 1.50× PE <code>.gz</code> · v0.3.0: 4.09× IUPAC-N 1t / 3.90× 8t · 1.11× PE <code>.gz</code> (−20–25% RSS) vs v0.2.0</sub></td>
      <td><sub>1.50s → <b>0.119s</b> (PE 16t) · 4.40s → <b>2.05s</b> (PE <code>.gz</code>)</sub></td>
      <td><sub>78M → <b>44M</b> (−44% &lt;57M stk, 0 VRAM)</sub></td>
      <td><sub>100% exact MD5 · N-wildcard + <code>--info-file</code></sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/trimmomatic-fast/README.md">trimmomatic-fast</a></b><br><sub>Trimmomatic v0.32 · <a href="https://github.com/usadellab/Trimmomatic">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btu170">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-11-0-86-9x.svg" alt="11.0-86.9x"><br><sub>22.5× SE <code>.gz</code> · 18.9× PE <code>.gz</code> · 18.2× PE 8t (v0.3.0: 1.15–1.16× plain 8t, −20% RSS vs v0.2.0)</sub></td>
      <td><sub>14.43s → <b>1.29s</b> (SE <code>.gz</code>) · 13.95s → <b>2.66s</b> (PE <code>.gz</code>)</sub></td>
      <td><sub>2.43G → <b>30M</b> SE <code>.gz</code> (−53% vs v0.1, 0 VRAM)</sub></td>
      <td><sub>8/8 exact SHA-256 · no MT deadlock (rc=1)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/fastqc-fast/README.md">fastqc-fast</a></b><br><sub>FastQC v0.11.2 · <a href="https://github.com/s-andrews/FastQC">Code</a> · <a href="https://www.bioinformatics.babraham.ac.uk/projects/fastqc/">Site</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-8-33-4x.svg" alt="6.8-33.4x"><br><sub>72.3× SAM · 64.8× varlen · 62.9× 500k FQ (v0.3.0: 3.64× SAM, 1.50× SE 1t vs v0.2.0)</sub></td>
      <td><sub>4.27s → <b>0.059s</b> (SAM, 16t) · 5.35s → <b>0.085s</b> (500k)</sub></td>
      <td><sub>369M → <b>31M</b> (−12×, 0 VRAM)</sub></td>
      <td><sub>9/9 bit-exact · L→L−2 Q=10 varlen OK</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/bbmerge-fast/README.md">bbmerge-fast</a></b><br><sub>BBTools BBMerge 38.94 · <a href="https://sourceforge.net/projects/bbmap/">Code</a> · <a href="https://doi.org/10.1371/journal.pone.0185056">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-3-2-13-1x.svg" alt="3.2-13.1x"><br><sub>3.6× 500k <code>.fq.gz</code> (10–13× CPU; 23–41× on 10k) · v0.2.0: 2.07× plain / 1.61× gz (1t) · −2.6× RSS (8t) vs v0.1.0</sub></td>
      <td><sub>3.22s → <b>0.89s</b> (500k <code>.fq.gz</code>, 16t) · 15.2s → <b>4.74s</b> (1t)</sub></td>
      <td><sub>515M → <b>5.0M</b> (−103× 1t) · 311M → <b>70M</b> (16t, 0 VRAM)</sub></td>
      <td><sub>100% seq/qual exact (18/18 verified, 99% agree, 1t=16t)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/pear-fast/README.md">pear-fast</a></b><br><sub>PEAR v0.9.2 (v0.2.0) · <a href="https://cme.h-its.org/exelixis/web/software/pear/">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btt593">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-9-2-30-3x.svg" alt="9.2-30.3x"><br><sub>30.3× 1t (+2.02× <code>.fq.gz</code> / +2.01× plain v0.2) · +1.40× 16t</sub></td>
      <td><sub>5.42s → <b>0.37s</b> (100k 16t) · 77.0s → <b>2.54s</b> (1t)</sub></td>
      <td><sub>114M → <b>19M</b> RAM 1t (0 VRAM)</sub></td>
      <td><sub>100.00% byte-exact SHA256 vs PEAR 0.9.2 (100k PE250)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-33-3-51-0x.svg" alt="33.3-51.0x"><br><sub>51.0× A5000 · 50.3× L40 vs 1t (100k PE 250bp) · 33.5× A5000 (200k PE 150bp)</sub></td>
      <td><sub>77.0s → <b>1.51s</b> (A5000) · <b>1.53s</b> (L40)</sub></td>
      <td><sub><b>0.26–0.48G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>10-way CPU=CU13=CU12 byte-exact</sub></td>
    </tr>
  </tbody>
</table>

</details>

**Genome comparison and assembly**

[MUMmer](tools/mummer-fast/README.md) · [VSEARCH](tools/vsearch-fast/README.md) · [Jellyfish](tools/jellyfish-fast/README.md) · [KMC](tools/kmc-fast/README.md) · [Velvet](tools/velvet-fast/README.md) · [IDBA-UD](tools/idba-fast/README.md) · [SOAPdenovo2](tools/soapdenovo2-fast/README.md)

<details>
<summary>Benchmarks · Genome comparison and assembly</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/mummer-fast/README.md">mummer-fast</a></b><br><sub>MUMmer 3.22 / NUCmer 3.07 (5 tools, v0.2.0) · <a href="https://github.com/mummer4/mummer">Code</a> · <a href="https://doi.org/10.1186/gb-2004-5-2-r12">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-14-4-18-7x.svg" alt="14.4-18.7x"><br><sub>18.7× <code>nucmer</code> (+1.29× v0.2) · +1.83× <code>show-snps</code> · +1.32× <code>mummer</code></sub></td>
      <td><sub>10.3s → <b>0.55s</b> (5 Mb <code>nucmer</code>) · 8.94s → <b>0.62s</b> (<code>mummer</code>)</sub></td>
      <td><sub>82M → <b>106–111M</b> (16t parallel SA, 0 VRAM)</sub></td>
      <td><sub>38/38 byte-exact · 100% SNPs · bidir <code>.delta</code></sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/vsearch-fast/README.md">vsearch-fast</a></b><br><sub>VSEARCH 2.21.1 · <a href="https://github.com/torognes/vsearch">Code</a> · <a href="https://doi.org/10.7717/peerj.2584">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-0-62-8x.svg" alt="6.0-62.8x"><br><sub>12.2× <code>usearch_global</code> 1t · 2.52× <code>derep</code> 16t · v0.3.0: 1.54× <code>usearch_global</code> (1t) / 1.36× (16t) · 1.30× <code>derep</code> (8t) · 1.14× <code>cluster_fast</code> vs v0.2.0</sub></td>
      <td><sub>15.6s → <b>9.09s</b> (1t) · 2.97s → <b>1.32s</b> (16t)</sub></td>
      <td><sub>34–154M RAM (zero <code>libz</code>, 0 VRAM)</sub></td>
      <td><sub>8/8 SHA-256 bit-exact vs v0.1.0 (1t=16t)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/jellyfish-fast/README.md">jellyfish-fast</a></b><br><sub>Jellyfish 2.3.0 (v0.2.0) · <a href="https://github.com/gmarcais/Jellyfish">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btr011">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-5-10-9x.svg" alt="6.5-10.9x"><br><sub>10.9× 1t / 6.5× 16t FASTQ · +3.25× <code>dump</code> · +2.58× <code>query</code> (v0.2)</sub></td>
      <td><sub>83.9s → <b>8.28s</b> (1t) · 8.94s → <b>1.37s</b> (16t)</sub></td>
      <td><sub>681 KB bin (0 VRAM)</sub></td>
      <td><sub>100.00% exact vs Jellyfish 2.3.0 (<code>diff=0</code>)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-18-4-22-7x.svg" alt="18.4-22.7x"><br><sub>22.7× A5000 · 20.4× L40 vs 1t (450 Mbp FASTQ <code>k=21 -C</code>)</sub></td>
      <td><sub>83.9s → <b>3.69s</b> (A5000) · <b>3.98s</b> (L40)</sub></td>
      <td><sub><b>1.8–2.0G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100% bit-exact <code>.jf</code> SHA256 (CPU=CU13=CU12)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/kmc-fast/README.md">kmc-fast</a></b><br><sub>KMC 3.0.0 (v0.2.0) · <a href="https://github.com/refresh-bio/KMC">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btx304">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-4-9-42-6x.svg" alt="4.9-42.6x"><br><sub>42.6× <i>Aquifex</i> · +3.50× <code>kmc_dump</code> 16t · −58% RSS (v0.2)</sub></td>
      <td><sub>2.13s → <b>0.05s</b> (<i>Aquifex</i>) · 4.15s → <b>0.85s</b> (450M)</sub></td>
      <td><sub>728 KB bin (zero disk spill, 0 VRAM)</sub></td>
      <td><sub>100.00% exact (<code>diff=0</code>) across 30 cases + 5 subtools</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-7-8-9-1x.svg" alt="7.8-9.1x"><br><sub>9.1× A5000 · 7.8× L40 vs 1t (450 Mbp FASTQ <code>k=25</code>)</sub></td>
      <td><sub>22.36s → <b>2.47s</b> (A5000) · <b>2.85s</b> (L40)</sub></td>
      <td><sub><b>1.8–2.3G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100% bit-exact <code>.kmc_pre/.kmc_suf</code> CPU=GPU</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/velvet-fast/README.md">velvet-fast</a></b><br><sub>Velvet v1.2.10 (<code>velveth</code> &amp; <code>velvetg</code>) · <a href="https://github.com/dzerbino/velvet">Code</a> · <a href="https://doi.org/10.1101/gr.074492.107">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-2-2-8x.svg" alt="2.2-2.8x"><br><sub>2.78× <code>shovill</code> · 2.62× <i>E. coli</i> PE 500k · 2.24× SE 1M (16t, default CPU)</sub></td>
      <td><sub>36.57s → <b>13.96s</b> (PE) · 22.53s → <b>8.11s</b> (<code>shovill</code>)</sub></td>
      <td><sub>0 VRAM (AVX-512 / AVX2)</sub></td>
      <td><sub>N50 11.8k vs 13.4k · max 44.3k · rec 99.1%</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-1-2-4x.svg" alt="2.1-2.4x"><br><sub>2.43× A5000 CU12 · 2.12× L40 CU13 (<i>E. coli</i> PE 500k)</sub></td>
      <td><sub>36.57s → <b>15.03s</b> (A5000) · <b>17.26s</b> (L40)</sub></td>
      <td><sub><b>0.89G</b> RAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>7/7 SHA-256 CPU=L40 CU13=A5000 CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/idba-fast/README.md">idba-fast</a></b><br><sub>IDBA-UD v1.1.1 (<code>idba_ud</code> &amp; <code>fq2fa</code>) · <a href="https://github.com/loneknightpy/idba">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/bts174">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-9-12-0x.svg" alt="2.9-12.0x"><br><sub>12.0× <code>fq2fa</code> (2M RSS) · 2.85× <code>idba_ud</code> 16t (+34% vs v0.1, v0.2.0)</sub></td>
      <td><sub>0.24s → <b>0.02s</b> (<code>fq2fa</code>) · 7.97s → <b>2.80s</b> (<code>idba_ud</code>)</sub></td>
      <td><sub>20M → <b>2M</b> (<code>fq2fa</code>) · 314M RAM (0 VRAM)</sub></td>
      <td><sub>KMER31 J=99.81% · 100% prec · bit-exact vs v0.1</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-3-0-3-4x.svg" alt="3.0-3.4x"><br><sub>3.40× L40 CU12 · 3.09× A5000 CU12 (<code>shovill</code> <code>idba_ud</code>)</sub></td>
      <td><sub>27.5s → <b>8.09s</b> (L40) · <b>8.91s</b> (A5000)</sub></td>
      <td><sub><b>0.64G</b> RAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100% SHA-256 CPU=L40=A5000 CU13=CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/soapdenovo2-fast/README.md">soapdenovo2-fast</a></b><br><sub>SOAPdenovo2 v2.04 (<code>SOAPdenovo-63mer</code>) · <a href="https://github.com/aquaskyline/SOAPdenovo2">Code</a> · <a href="https://doi.org/10.1186/2047-217X-1-18">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-4-4-10-4x.svg" alt="4.4-10.4x"><br><sub>10.42× 16t / 10.05× 8t (250k PE100) · 10.38× <code>shovill</code> · v0.2.0</sub></td>
      <td><sub>4.81s → <b>0.48s</b> (8t) · <b>0.46s</b> (16t)</sub></td>
      <td><sub>825M → <b>75M</b> RAM (−11×, 0 VRAM)</sub></td>
      <td><sub>J-31=0.9941 · RC anchor fixed · bit-exact</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-3-2-4-2x.svg" alt="3.2-4.2x"><br><sub>4.15× L40 CU13 (<i>E. coli</i> 500k) · 3.67× A5000 · 3.23× <code>shovill</code></sub></td>
      <td><sub>110.60s → <b>26.65s</b> (L40) · 12.53s → <b>3.88s</b> (L40)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256 CPU=L40=A5000 CU13=CU12</sub></td>
    </tr>
  </tbody>
</table>

</details>

**Mapping and transcript assembly**

[minimap2](tools/minimap2-fast/README.md) · [STAR](tools/star-fast/README.md) · [Bowtie 1](tools/bowtie1-fast/README.md) · [GMAP](tools/gmap-fast/README.md) · [Cufflinks](tools/cufflinks-fast/README.md)

<details>
<summary>Benchmarks · Mapping and transcript assembly</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><b><a href="tools/minimap2-fast/README.md">minimap2-fast</a></b><br><sub>minimap2 2.17 · <a href="https://github.com/lh3/minimap2">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/bty191">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-1-1-2-0x.svg" alt="1.1-2.0x"><br><sub>1.86× <code>asm5</code> · 1.76× <code>ont</code> PAF · 1.31× <code>ont -c</code> · 1.02× <code>sr</code> PE · v0.3.0: 1.40× <code>hifi</code> / 1.37× <code>ont -c</code> &amp; <code>sr</code> PE (16t, −21–24% RSS) vs v0.2.0</sub></td>
      <td><sub>0.81s → <b>0.46s</b> (ONT PAF) · 2.24s → <b>1.73s</b> (<code>sr</code>)</sub></td>
      <td><sub>620M → <b>259M</b> ONT <code>-c</code> (−58%, 0 VRAM)</sub></td>
      <td><sub>97.5–98.5% / 100% strand · bit-exact vs v0.1</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-4-8-8-8x.svg" alt="4.8-8.8x"><br><sub>8.79× <code>map-hifi</code> · 6.43× <code>map-ont</code> (A5000; 7.98×/6.15× L4) · 2.17× <code>sr</code> PE SAM</sub></td>
      <td><sub>9.67s → <b>1.10s</b> (HiFi) · 10.7s → <b>1.66s</b> (ONT)</sub></td>
      <td><sub><b>0.40–1.01G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>CPU=CU13=CU12 exact across L4/A5000/L40</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/star-fast/README.md">star-fast</a></b><br><sub>STAR 2.7.1a (<code>STAR</code> spliced RNA-seq) · <a href="https://github.com/alexdobin/STAR">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/bts635">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-13-4-34-2x.svg" alt="13.4-34.2x"><br><sub>v0.3.0: 3.05× SE 16t (50.8× stk) · 2.57× PE 16t (~205× stk) · 2.36× <code>.fq.gz</code> · 1.97× BAM vs v0.2.0</sub></td>
      <td><sub>59.9s → <b>0.89s</b> (PE) · 8.90s → <b>0.46s</b> (idx)</sub></td>
      <td><sub>2.76G → <b>193M</b> RAM (−14.3×, 0 VRAM)</sub></td>
      <td><sub>SJ rec 0.9997 · Gene r=0.9972 · bit-exact</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-16-1-19-9x.svg" alt="16.1-19.9x"><br><sub>19.9× H100 · 16.4× A5000 · 16.1× L40 (PE 100k pairs; 1.37× over 1t CPU on L40)</sub></td>
      <td><sub>34.6s → <b>1.74s</b> (H100) · <b>2.11s</b> (A5000) · <b>2.15s</b> (L40)</sub></td>
      <td><sub>2.91G → <b>474–501M</b> RAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>CPU=CU13=CU12 exact (L40/A5000/H100)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/bowtie1-fast/README.md">bowtie1-fast</a></b><br><sub>Bowtie 1 v0.12.7 (<code>bowtie</code> &amp; <code>bowtie-build</code>) · <a href="https://github.com/BenLangmead/bowtie">Code</a> · <a href="https://doi.org/10.1186/gb-2009-10-3-r25">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-3-5-2x.svg" alt="2.3-5.2x"><br><sub>5.19× <code>-v 0</code> 16t / <code>-v 2</code> 1t · 4.96× <code>bowtie-build</code> · 3.53× <code>-n 2</code> 16t · v0.2.0: 2.55× PE <code>-v 2</code> (1t) · 1.46× (8t) · 1.27× SE <code>-v 0</code> (16t) vs v0.1.0</sub></td>
      <td><sub>3.53s → <b>0.68s</b> (1M <code>-v 0</code>) · 3.37s → <b>0.68s</b> (build)</sub></td>
      <td><sub>9M → <b>56M</b> RAM (0 VRAM, AVX-512 / AVX2)</sub></td>
      <td><sub>100.00% mapped · bidir <code>.ebwt</code> <code>diff=0</code></sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-13-3-21-0x.svg" alt="13.3-21.0x"><br><sub>21.0× A5000 / 18.8× L40 (<code>-v 2</code> vs 1t) · 15.2× A5000 (<code>-n 2</code> vs 1t)</sub></td>
      <td><sub>29.82s → <b>1.42s</b> (A5000) · 22.16s → <b>1.46s</b> (A5000)</sub></td>
      <td><sub><b>0.25–0.63G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100.000% SHA-256 CPU=L40=A5000 CU13=CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/gmap-fast/README.md">gmap-fast</a></b><br><sub>GMAP / GSNAP 2019-09-12 · <a href="http://research-pub.gene.com/gmap/">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/bti310">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-1-2-19-8x.svg" alt="1.2-19.8x"><br><sub>41.6× 1t / 16.4× 16t <code>gmap</code> · v0.3.0: 3.25× <code>gmap</code> 16t / 1.77× <code>gsnap</code> SE vs v0.2.0</sub></td>
      <td><sub>14.99s → <b>0.36s</b> (1t) · 1.31s → <b>0.08s</b> (16t)</sub></td>
      <td><sub>448M → <b>226M</b> RAM (0 VRAM)</sub></td>
      <td><sub>gmap jF1=99.74% · gsnap jF1=97.83% (1 FP)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-0-3-1-3x.svg" alt="0.3-1.3x"><br><sub>1.32× CU12 / 1.22× CU13 SE · 0.51× PE (H2D/D2H, CPU default)</sub></td>
      <td><sub>2.37s → <b>1.79s</b> (A40 SE)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device cuda</code>)</sub></td>
      <td><sub>100% SHA-256 CPU=CU13=CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/cufflinks-fast/README.md">cufflinks-fast</a></b><br><sub>Cufflinks v2.2.1 · <a href="https://github.com/cole-trapnell-lab/cufflinks">Code</a> · <a href="https://doi.org/10.1038/nbt.1621">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-12-1-19-8x.svg" alt="12.1-19.8x"><br><sub>19.8× SAM / 17.7× BAM (<code>-G</code>) · 12.8× SAM / 12.1× BAM (de novo) · v0.2.0</sub></td>
      <td><sub>3.36s → <b>0.17s</b> (SAM) · 2.55s → <b>0.20s</b> (de novo)</sub></td>
      <td><sub>39.4M → <b>19.0M</b> RAM (0 VRAM)</sub></td>
      <td><sub>r=0.999107 · <code>-u</code> rescue EM · bit-exact vs v0.1.0</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-1x.svg" alt="2.1x"><br><sub>2.1× L40 CU13 (200k spliced PE BAM <code>-G</code>)</sub></td>
      <td><sub>1.84s → <b>0.88s</b> (L40)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256==CPU</sub></td>
    </tr>
  </tbody>
</table>

</details>

**Sequence features and annotation**

[ARAGORN](tools/aragorn-fast/README.md) · [Barrnap](tools/barrnap-fast/README.md) · [Glimmer](tools/glimmer3-fast/README.md) · [FIMO](tools/fimo-fast/README.md) · [MinCED](tools/minced-fast/README.md) · [PILER-CR](tools/pilercr-fast/README.md) · [gffread](tools/gffread-fast/README.md)

<details>
<summary>Benchmarks · Sequence features and annotation</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/aragorn-fast/README.md">aragorn-fast</a></b><br><sub>ARAGORN v1.2.36 (v0.2.0) · <a href="http://www.ansikte.se/ARAGORN/">Code</a> · <a href="https://doi.org/10.1093/nar/gkh152">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-16-9-69-9x.svg" alt="16.9-69.9x"><br><sub>69.9× introns · +1.33× bact / +1.28× <code>-mt</code> (v0.2)</sub></td>
      <td><sub>22.2s → <b>0.55s</b> (63M meta) · 5.59s → <b>0.08s</b> (archaea <code>-i</code>)</sub></td>
      <td><sub>2M → <b>7–73M</b> RAM (0 VRAM)</sub></td>
      <td><sub>36/36 exact 0B diff (Prokka <code>-w</code>, <code>-q</code>, <code>-mt</code>, 1t=16t)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/barrnap-fast/README.md">barrnap-fast</a></b><br><sub>Barrnap 0.9 (v0.2.0) · <a href="https://github.com/tseemann/barrnap">Code</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-5-7-58-1x.svg" alt="5.7-58.1x"><br><sub>9.6× <code>bac</code> (+1.50× v0.2, −40% RSS) · +1.40× <code>arc</code> · +1.37× <code>euk</code></sub></td>
      <td><sub>1.39s → <b>0.15s</b> (E. coli, 16t) · 51.1s → <b>0.88s</b> (56M)</sub></td>
      <td><sub>3.16G → <b>251M</b> RAM (−12.6×, 0 VRAM)</sub></td>
      <td><sub>100% hits across 4 kingdoms (264/264 0bp diff, 1t=16t)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/glimmer3-fast/README.md">glimmer3-fast</a></b><br><sub>Glimmer 3.02 (5 tools, v0.2.0) · <a href="https://ccb.jhu.edu/software/glimmer/">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btm009">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-14-4-92-5x.svg" alt="14.4-92.5x"><br><sub>92.5× <code>build-icm</code> · +1.94× 20m <code>glimmer3 -l</code> · +1.85× 5m (v0.2)</sub></td>
      <td><sub>104.3s → <b>1.13s</b> (<code>build-icm</code>) · 35.4s → <b>0.78s</b> (5 Mbp)</sub></td>
      <td><sub>11–337M RAM (zero <code>libstdc++</code>, 0 VRAM)</sub></td>
      <td><sub>bidir <code>.icm</code> · 98.8–99.5% stop · 1t=16t</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/fimo-fast/README.md">fimo-fast</a></b><br><sub>MEME 4.11 (v0.2.0) · <a href="https://meme-suite.org/">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btr064">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-22-4-445x.svg" alt="22.4-445x"><br><sub>445× <code>fimo</code> DNA (+1.77× v0.2) · +1.78× <code>mast</code> · −33% RSS</sub></td>
      <td><sub>467s → <b>1.05s</b> (50 motifs × 37.9M) · 38.0s → <b>0.31s</b></sub></td>
      <td><sub>4–294M → <b>98–142M</b> RAM (0 VRAM)</sub></td>
      <td><sub>99.1–99.9% recall · r=0.99998 · 1t=16t</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-46-299x.svg" alt="46-299x"><br><sub>299× <code>fimo</code> E2E (3,797× GPU scan) · 49× prot · 46× <code>mast</code> (L40/L4/A5000)</sub></td>
      <td><sub>467s → <b>1.56s</b> (0.12s scan L40) · 58.9s → <b>1.15s</b></sub></td>
      <td><sub><b>0.24–0.48G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>CPU=CU13=CU12 exact (14/14 configs)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/minced-fast/README.md">minced-fast</a></b><br><sub>MinCED 0.4.2 (v0.2.0) · <a href="https://github.com/ctSkennerton/minced">Code</a> · <a href="https://doi.org/10.1186/1471-2105-8-209">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-19-9-38-5x.svg" alt="19.9-38.5x"><br><sub>38.5× 111M (+1.53× 1t / +1.17× 16t v0.2) · 22.1× 2.9M</sub></td>
      <td><sub>7.02s → <b>0.18s</b> (111M 16t) · 0.62s → <b>0.028s</b> (2.9M)</sub></td>
      <td><sub>1.41G → <b>108M</b> RAM (−13×, 0 VRAM)</sub></td>
      <td><sub>100% byte-exact vs Java MinCED (7 genomes + 111M)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-9-7-10-8x.svg" alt="9.7-10.8x"><br><sub>10.8× A5000 · 9.7× L40 (111.3 Mbp metagenome incl. CUDA init)</sub></td>
      <td><sub>7.02s → <b>0.65s</b> (A5000) · <b>0.72s</b> (L40)</sub></td>
      <td><sub><b>0.32–0.54G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>10-way CPU=CU13=CU12 byte-exact</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/pilercr-fast/README.md">pilercr-fast</a></b><br><sub>PILER-CR v1.06 (v0.2.0) · <a href="https://www.drive5.com/pilercr/">Code</a> · <a href="https://doi.org/10.1186/1471-2105-8-18">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-21-2-64-4x.svg" alt="21.2-64.4x"><br><sub>64.4× meta (+2.57× 1t / +4.42× scan v0.2) · −32.5% <code>.gz</code> RSS</sub></td>
      <td><sub>18.68s → <b>0.29s</b> (99.5M 16t) · 1.04s → <b>0.049s</b> (2.9M)</sub></td>
      <td><sub>142M → <b>99M</b> RAM (0 VRAM)</sub></td>
      <td><sub>49/49 (100%) recall &amp; exact consensus · 0/80 FPs</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-13-8-16-7x.svg" alt="13.8-16.7x"><br><sub>16.7× L40 · 15.1× A5000 · 13.8× A40 (99.5 Mbp metagenome)</sub></td>
      <td><sub>18.68s → <b>1.12s</b> (L40) · <b>1.24s</b> (A5000)</sub></td>
      <td><sub>257–278M RSS (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>CPU=CU13=CU12 byte-exact (L40/A5000/A40)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/gffread-fast/README.md">gffread-fast</a></b><br><sub>Cufflinks v2.2.1 (<code>gffread</code> &amp; <code>cuffcompare</code>) · <a href="https://github.com/gpertea/gffread">Code</a> · <a href="https://doi.org/10.12688/f1000research.23297.2">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-5-0-16-4x.svg" alt="5.0-16.4x"><br><sub>16.39× <code>cuffcompare</code> 50k · 5.42× 100k <code>-w/-x/-y</code> · 5.06× 50k (v0.2.0)</sub></td>
      <td><sub>3.85s → <b>0.71s</b> (100k) · 11.64s → <b>0.71s</b> (<code>cc</code>)</sub></td>
      <td><sub>304M → <b>154M</b> RAM (−49%, 0 VRAM)</sub></td>
      <td><sub>50k/50k exact · bit-exact vs v0.1.0</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-1-9-2-0x.svg" alt="1.9-2.0x"><br><sub>2.01× A5000 CU12 · 1.89× L40 CU13 (100k <code>-w/-x/-y</code>)</sub></td>
      <td><sub>3.03s → <b>1.51s</b> (A5000) · <b>1.60s</b> (L40)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256 CPU=L40 CU13=A5000 CU12</sub></td>
    </tr>
  </tbody>
</table>

</details>

**Files, intervals and variants**

[Picard](tools/picard-fast/README.md) · [BEDOPS](tools/bedops-fast/README.md) · [BCFtools](tools/bcftools-fast/README.md) · [CDBFASTA](tools/cdbfasta-fast/README.md) · [VarScan](tools/varscan-fast/README.md)

<details>
<summary>Benchmarks · Files, intervals and variants</summary>

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/picard-fast/README.md">picard-fast</a></b><br><sub>Picard 2.23.4 (9 tools) · <a href="https://github.com/broadinstitute/picard">Code</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-8-9-33-3x.svg" alt="8.9-33.3x"><br><sub>10.3× <code>MarkDuplicates</code> · 9.5× <code>SortSam</code> · 33.3× metrics (16t) · v0.2.0: 1.35× RG (8t) · 1.12× SortSam (16t) · −22% RG RSS vs v0.1.0</sub></td>
      <td><sub>11.9s → <b>1.16s</b> (MarkDup) · 3.93s → <b>0.118s</b> (AlignMetrics)</sub></td>
      <td><sub>3.82G → <b>32–74M</b> (−51–118×, 0 VRAM)</sub></td>
      <td><sub>100% exact (20/20 verified · bidir <code>.bai</code>)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/bedops-fast/README.md">bedops-fast</a></b><br><sub>BEDOPS 2.4.1 (5 tools) · <a href="https://github.com/bedops/bedops">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/bts277">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-16-4-36-7x.svg" alt="16.4-36.7x"><br><sub>40.3× <code>bedmap</code> · 31.6× <code>-u</code> · 24.5× <code>-i</code> (v0.3.0: 1.36–1.47× 16t vs v0.2.0)</sub></td>
      <td><sub>1.19s → <b>0.027s</b> (<code>bedmap</code> 500K) · 0.63s → <b>0.036s</b> (<code>sort-bed</code>)</sub></td>
      <td><sub>35M → <b>29M</b> <code>-i</code> · 39–53M RAM (0 VRAM)</sub></td>
      <td><sub>EXACT · <code>--kth 0.0</code> fixed · <code>#11B</code> exact</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/bcftools-fast/README.md">bcftools-fast</a></b><br><sub>bcftools 1.13 (10 subcmds) · <a href="https://github.com/samtools/bcftools">Code</a> · <a href="https://doi.org/10.1093/gigascience/giab008">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-7-18-3x.svg" alt="6.7-18.3x"><br><sub>9.40× <code>view gz</code> · 9.29× <code>index</code> · 8.23× <code>filter</code> · 7.27× <code>stats</code> (8t) · v0.3.0: 2.04× <code>bcf→vcf</code> (1t) / 1.50× (8t) · 1.40× <code>view flt</code> (8t) · 1.24× <code>view gz</code> (16t) vs v0.2.0</sub></td>
      <td><sub>0.94s → <b>0.10s</b> (<code>view</code>) · 0.65s → <b>0.07s</b> (<code>csi</code>)</sub></td>
      <td><sub>26M → <b>19M</b> <code>bcf→vcf</code> (−27%, 0 VRAM)</sub></td>
      <td><sub>100% EXACT (AF bin drift fixed) · bidir CSI</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/cdbfasta-fast/README.md">cdbfasta-fast</a></b><br><sub>CDBFASTA v0.99 &amp; CDBYANK v0.981 · <a href="https://github.com/gpertea/cdbfasta">Code</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-7-40-6x.svg" alt="6.7-40.6x"><br><sub>40.6× SwissProt <code>-m</code> (3M keys) · 12.0× 575k · 6.7× 2M FASTQ · 3.5× <code>cdbyank</code> (16t) · v0.2.0: 1.85× FASTQ / 1.78× FASTA CPU · 1.94× <code>-i</code> (8t) vs v0.1.0</sub></td>
      <td><sub>21.13s → <b>0.52s</b> (<code>-m</code>) · 1.68s → <b>0.14s</b> (575k)</sub></td>
      <td><sub>0 VRAM (AVX-512 / AVX2)</sub></td>
      <td><sub>100.00% BIT-EXACT <code>.cidx</code> &amp; <code>cdbyank</code> + bidir stock</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-3-0-3-6x.svg" alt="3.0-3.6x"><br><sub>3.6× L40 / 3.3× A5000 2M FASTQ · 3.0× A5000 575k</sub></td>
      <td><sub>3.36s → <b>0.94s</b> (L40) · 1.68s → <b>0.56s</b> (A5000)</sub></td>
      <td><sub><b>0.34G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100.00% BIT-EXACT Stock=CPU=CU13=CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/varscan-fast/README.md">varscan-fast</a></b><br><sub>VarScan 2 v2.3.7 (zero-JVM) · <a href="https://dkoboldt.github.io/varscan/">Code</a> · <a href="https://doi.org/10.1101/gr.129684.111">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-44-549x.svg" alt="44-549x"><br><sub>549.3× indel · 440.8× cns · 434.5× snp · 386.7× <code>somatic</code> (16t, v0.2.0)</sub></td>
      <td><sub>16.48s → <b>0.03s</b> (indel) · 17.38s → <b>0.04s</b> (snp)</sub></td>
      <td><sub>1.56G → <b>70M</b> RAM (−22×, 0 VRAM)</sub></td>
      <td><sub>100% SHA-256 == Java 2.3.7 (US locale)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-14-2-32-9x.svg" alt="14.2-32.9x"><br><sub>32.9× A5000 / 25.9× L40 (500k×4s) · 28.0× A5000 (2M)</sub></td>
      <td><sub>34.72s → <b>1.06s</b> (A5000) · 42.76s → <b>1.53s</b> (A5000)</sub></td>
      <td><sub><b>0.28–0.51G</b> RAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100% SHA-256 Stock=CPU=L40=A5000</sub></td>
    </tr>
  </tbody>
</table>

</details>

</details>

## Install a Single Tool

Install **any single tool** directly from the command line without cloning or building all of `fastbio`:

```bash
# Install one tool into ~/.local/bin (downloads prebuilt Linux x86_64 binary + CUDA libs + drop-in alias)
curl -fsSL https://raw.githubusercontent.com/jsaldk/fastbio/main/install.sh | bash -s -- famsa

# Install several tools at once or into a custom prefix
curl -fsSL https://raw.githubusercontent.com/jsaldk/fastbio/main/install.sh | bash -s -- --prefix /opt/fastbio mafft muscle enzymm

# Build a single tool from source (uses git sparse-checkout — downloads ONLY tools/<tool>/, not all of fastbio)
curl -fsSL https://raw.githubusercontent.com/jsaldk/fastbio/main/install.sh | bash -s -- --source famsa

# List featured tools. Use --list-all to include additional tools.
curl -fsSL https://raw.githubusercontent.com/jsaldk/fastbio/main/install.sh | bash -s -- --list
```

Every single-tool tarball includes the zero-dependency binary, dual CUDA 13/12 `.so` libraries (`dlopen`, automatic CPU fallback if no GPU), and the drop-in upstream CLI wrapper (e.g., `muscle`, `mafft`, `famsa`, `plmc`, `enzymm`). Pass `--no-wrapper` to skip installing the short upstream alias, or `--cpu-only` when building with `--source`.

---

## Build the Full Suite

```bash
./scripts/build_all.sh
./dist/bin/fastbio list     # Add --all to include additional tools
./dist/bin/fastbio bench    # Print benchmark table
./dist/bin/fastbio info     # Inspect local CPU SIMD ISAs & NVIDIA GPUs
./dist/bin/fastbio doctor   # Verify toolchain and shared library health
```

The `--all` flag also works with `help`, `bench`, `info` and `doctor`.

Drop-in compatibility wrappers matching the exact upstream flags live in [`wrappers/`](wrappers/README.md).

## Opt-In Experimental Consumers

- **[`openmm-opt`](tools/openmm-opt/README.md)** (upstream **`gelnesr/openmm-opt` `v0.1.0@09db3b44`** on **OpenMM 8.4**, Coffee-Ware Rev 1; wrapper [`wrappers/openmm-opt-verify`](wrappers/openmm-opt-verify)) — strictly **opt-in experimental** verification consumer. No global install, no autoload hook in stock environments, and no production switch. Verified on `NVIDIA L4` (`mixed` precision, DHFR cubic/triclinic): `pme` `1.08–1.13×` (`3.0e-6` force rel L2) and `prolate` `1.45–1.57×` (`6.1–6.4e-4` force rel L2), preserving orthorhombic box and NVT occupancy scope limits (including the two `dhfr_cubic` occupancy misses at seeds 71/197; triclinic `double`, tethered `CustomExternalForce`, and out-of-scope workflows remain stock-only).

## Core Design Principles

1. **Zero-Python, Zero-External-Link Binaries:** Every CLI links only `libc`, `libm`, and `libgcc_s`.
2. **Automatic GPU-to-CPU Fallback (`--device auto`):** Loads CUDA 13 or CUDA 12 (`sm_75..sm_120`) via `dlopen` when a GPU is present and falls back to multithreaded CPU SIMD (`AMX-BF16 → AVX-512 → AVX2`) on CPU-only nodes.
3. **Strict Numerical Parity First:** Verified head-to-head against unmodified upstream references on public datasets.
4. **No Redistributed Weights:** Export checkpoints locally from upstream sources via each tool's `tools/export_weights.py` or `--build-pack`. See [NOTICE.md](NOTICE.md).

## Verification & License

```bash
(cd cli && cargo test)
for dir in tools/*; do (cd "$dir" && cargo test); done
./scripts/check_public_hygiene.sh
```

Each tool directory carries its own `tools/<tool>/LICENSE` matching or compatible with its upstream license; the top-level `fastbio` harness (`cli/`, `install.sh`, `scripts/`, `wrappers/`) is MIT-licensed ([LICENSE](LICENSE)). **No pretrained weights or reference databases are distributed** — users fetch checkpoints directly from upstream sources under the original authors' code and weight licenses; see [NOTICE.md](NOTICE.md) for all upstream repo, model, and license links.

## Original Tools, Authors, and Papers

See [NOTICE.md](NOTICE.md) for the full list of upstream projects, authors and licenses.

<details>
<summary>Papers, repositories and license links</summary>

| Original Tool | Original Authors | Links & License |
| :--- | :--- | :--- |
| [**MUSCLE 5**](https://github.com/rcedgar/muscle) | Robert C. Edgar | [Code](https://github.com/rcedgar/muscle) · [Paper](https://doi.org/10.1038/s41467-022-34630-w) · GPL-3.0 · [fastbio](tools/muscle-fast/README.md) |
| [**MAFFT**](https://mafft.cbrc.jp/alignment/software/) | Kazutaka Katoh, Daron M. Standley et al. (MAFFT); Lucas Goiriz (`luksgrin`, rust-MAFFT) | [MAFFT](https://mafft.cbrc.jp/alignment/software/) · [rust-MAFFT](https://github.com/luksgrin/rust-MAFFT) · [Paper](https://doi.org/10.1093/molbev/mst010) · BSD-3 & MIT · [fastbio](tools/mafft-fast/README.md) |
| [**FAMSA 2**](https://github.com/refresh-bio/FAMSA) | Adam Gudyś, Andrzej Zieleziński, Cedric Notredame, Agnieszka Debudaj-Grabysz & Sebastian Deorowicz (REFRESH) | [Code](https://github.com/refresh-bio/FAMSA) · [FAMSA 2](https://doi.org/10.1038/s41587-026-03095-3) · [FAMSA](https://www.nature.com/articles/srep33964) · GPL-3.0 · [fastbio](tools/famsa-fast/README.md) |
| [**PLMC**](https://github.com/debbiemarkslab/plmc) | T. Hopf, J. Ingraham, F. Poelwijk, C. Schärfe, M. Springer, C. Sander & D. Marks (Marks Lab) | [Code](https://github.com/debbiemarkslab/plmc) · [Paper](https://www.nature.com/articles/nbt.3769) · MIT · [fastbio](tools/plmc-cuda/README.md) |
| [**GEMME**](http://www.lcqb.upmc.fr/GEMME/) | Elodie Laine, Yasaman Karami & Alessandra Carbone (LCQB, Sorbonne Univ.) | [Code](http://www.lcqb.upmc.fr/GEMME/) · [Paper](https://doi.org/10.1093/molbev/msz179) · MIT · [fastbio](tools/gemme-fast/README.md) |
| [**CataPro**](https://github.com/zchwang/CataPro) | Zechen Wang et al. (Shandong Univ.); Elnaggar et al. (Rostlab); Edwards et al. | [Code](https://github.com/zchwang/CataPro) · [Paper](https://doi.org/10.1038/s41467-025-58038-4) · [ProtT5](https://huggingface.co/Rostlab/prot_t5_xl_half_uniref50-enc) · [MolT5](https://huggingface.co/laituan245/molt5-base-smiles2caption) · MIT · [fastbio](tools/catapro-fast/README.md) |
| [**GrASP**](https://github.com/tiwarylab/GrASP) | Zachary Smith, Pratyush Tiwary et al. (Tiwary Research Group, UMD) | [Code](https://github.com/tiwarylab/GrASP) · [Paper](https://pubs.acs.org/doi/10.1021/acs.jcim.3c01698) · MIT · [fastbio](tools/grasp-fast/README.md) |
| [**EnzyMM**](https://github.com/RayHackett/enzymm) | Raymund E. Hackett (LUMC) & M-CSA / Jess authors | [Code](https://github.com/RayHackett/enzymm) · [Paper](https://doi.org/10.64898/2026.02.10.705182) · [M-CSA](https://www.ebi.ac.uk/thornton-srv/m-csa/) · MIT · [fastbio](tools/enzymm-fast/README.md) |
| [**AllMetal3D**](https://lcbc-epfl.github.io/allmetal3d/) | Simon L. Dürr & Ursula Rothlisberger (LCBC, EPFL) | [Code](https://lcbc-epfl.github.io/allmetal3d/) · [Paper](https://doi.org/10.1101/2025.02.05.636627) · MIT · [fastbio](tools/allmetal3d-fast/README.md) |
| [**Squidly**](https://github.com/WRiegs/Squidly) | WRiegs et al. (Squidly) & Zeming Lin et al. (Meta FAIR, ESM-2) | [Code](https://github.com/WRiegs/Squidly) · [Paper](https://www.biorxiv.org/content/10.1101/2025.06.13.659624v1) · [ESM-2](https://www.science.org/doi/10.1126/science.ade2574) · MIT · [fastbio](tools/squidly-fast/README.md) |
| [**FieldTools**](https://github.com/bunzela/FieldTools) | Hira Jabeen, Michael Beer, James Spencer, Marc W. van der Kamp, H. Adrian Bunzel & Adrian J. Mulholland | [Code](https://github.com/bunzela/FieldTools) · [Paper](https://doi.org/10.1021/acscatal.3c05302) · MIT · [fastbio](tools/fieldtools-fast/README.md) |
| [**Kraken 2**](https://github.com/DerrickWood/kraken2) | Derrick E. Wood, Jennifer Lu & Ben Langmead | [Code](https://github.com/DerrickWood/kraken2) · [Paper](https://doi.org/10.1186/s13059-019-1891-0) · MIT · [fastbio](tools/kraken2-fast/README.md) |
| [**Prodigal**](https://github.com/hyattpd/Prodigal) | Doug Hyatt, Gwo-Liang Chen, Philip F. LoCascio, Miriam L. Land, Frank W. Larimer & Loren J. Hauser (ORNL / UT) | [Code](https://github.com/hyattpd/Prodigal) · [Paper](https://doi.org/10.1186/1471-2105-11-119) · GPL-3.0 · [fastbio](tools/prodigal-fast/README.md) |
| [**FastTree**](http://www.microbesonline.org/fasttree/) | Morgan N. Price, Paramvir S. Dehal & Adam P. Arkin (LBNL) | [Code](http://www.microbesonline.org/fasttree/) · [Paper](https://doi.org/10.1371/journal.pone.0009490) · GPL-2.0-or-later · [fastbio](tools/fasttree-fast/README.md) |
| [**EMBOSS needle / water**](https://emboss.sourceforge.net/) | Peter Rice, Ian Longden & Alan Bleasby | [Code](https://emboss.sourceforge.net/) · [Paper](https://doi.org/10.1016/S0168-9525(00)02024-2) · GPL-2.0 / LGPL-2.0 · [fastbio](tools/emboss-align-fast/README.md) |
| [**HMMER**](http://hmmer.org) | Sean R. Eddy and the HMMER development team (Eddy/Rivas Lab, Harvard) | [Code](https://github.com/EddyRivasLab/hmmer) · [Paper](https://doi.org/10.1371/journal.pcbi.1002195) · BSD-3-Clause · [fastbio](tools/hmmer-fast/README.md) |
| [**DSSP**](https://github.com/PDB-REDO/dssp) | Wolfgang Kabsch & Christian Sander (algorithm); Maarten L. Hekkelman (DSSP 2.x); Wouter G. Touw, Robbie P. Joosten, Gert Vriend et al. (PDB-REDO) | [Code](https://github.com/PDB-REDO/dssp) · [Paper](https://doi.org/10.1002/bip.360221211) · [Databanks](https://doi.org/10.1093/nar/gku1028) · BSL-1.0 · [fastbio](tools/dssp-fast/README.md) |
| [**TM-align**](https://zhanggroup.org/TM-align/) | Yang Zhang & Jeffrey Skolnick | [Code](https://zhanggroup.org/TM-align/) · [Paper](https://doi.org/10.1093/nar/gki524) · TM-align permissive notice · [fastbio](tools/tmalign-fast/README.md) |
| [**LoL-align**](https://github.com/steineggerlab/foldseek) (Foldseek `--alignment-type 3`) | Lasse Reifenrath, Michel van Kempen, Gyuri Kim, Sukhwan Kim, Milad Radnezhad, Milot Mirdita, Martin Steinegger & Johannes Söding | [Code](https://github.com/steineggerlab/foldseek) · [Paper](https://doi.org/10.1038/s41592-026-03249-w) · GPL-3.0 · [fastbio](tools/lolalign-fast/README.md) |
| [**BWA-MEM**](https://github.com/lh3/bwa) (`bwa mem` / `bwa index` 0.7.17) | Heng Li | [Code](https://github.com/lh3/bwa) · [Paper](https://arxiv.org/abs/1303.3997) · GPL-3.0 · [fastbio](tools/bwamem-fast/README.md) |
| [**fpocket**](https://github.com/Discngine/fpocket) (4.0) | Vincent Le Guilloux, Peter Schmidtke & Pierre Tufféry | [Code](https://github.com/Discngine/fpocket) · [Paper](https://doi.org/10.1186/1471-2105-10-168) · MIT · [fastbio](tools/fpocket-fast/README.md) |
| [**CD-HIT**](https://github.com/weizhongli/cdhit) (4.8.1) | Weizhong Li, Adam Godzik, Limin Fu, Beifang Niu, Zhengwei Zhu & Sitao Wu | [Code](https://github.com/weizhongli/cdhit) · [Paper 2006](https://doi.org/10.1093/bioinformatics/btl158) · [Paper 2012](https://doi.org/10.1093/bioinformatics/bts565) · GPL-2.0 · [fastbio](tools/cdhit-fast/README.md) |
| [**Clustal Omega**](http://www.clustal.org/omega/) (v1.2.4) | Fabian Sievers, Andreas Wilm, David Dineen, Toby J. Gibson, Kevin Karplus, Weizhong Li, Rodrigo Lopez, Hamish McWilliam, Michael Remmert, Johannes Söding, Julie D. Thompson & Desmond G. Higgins | [Code](http://www.clustal.org/omega/) · [Paper](https://doi.org/10.1038/msb.2011.75) · GPL-2.0 · [fastbio](tools/clustalo-fast/README.md) |
| [**trimAl**](https://github.com/inab/trimal) (v1.4.rev15) | Salvador Capella-Gutierrez, Jose M. Silla-Martinez & Toni Gabaldón | [Code](https://github.com/inab/trimal) · [Paper](https://doi.org/10.1093/bioinformatics/btp348) · GPL-3.0 · [fastbio](tools/trimal-fast/README.md) |
| [**PROPKA**](https://github.com/jensengroup/propka) (3.5.1) | Jan H. Jensen, Mats H. M. Olsson, Chresten R. Søndergaard, Michal Rostkowski, Hui Li, Andrew D. Robertson & Delphine C. Bas | [Code](https://github.com/jensengroup/propka) · [Paper](https://doi.org/10.1021/ct100578z) · LGPL-2.1 · [fastbio](tools/propka-fast/README.md) |
| [**FreeSASA**](https://github.com/mittinatten/freesasa) (2.2.1) | Simon Mitternacht | [Code](https://github.com/mittinatten/freesasa) · [Paper](https://doi.org/10.12688/f1000research.7931.1) · MIT · [fastbio](tools/freesasa-fast/README.md) |
| [**BEDTools**](https://github.com/arq5x/bedtools2) (v2.31.1) | Aaron R. Quinlan & Ira M. Hall | [Code](https://github.com/arq5x/bedtools2) · [Paper](https://doi.org/10.1093/bioinformatics/btq033) · MIT · [fastbio](tools/bedtools-fast/README.md) |
| [**Infernal**](https://github.com/EddyRivasLab/infernal) (`cmsearch` / `cmscan` 1.1.2) | Eric P. Nawrocki & Sean R. Eddy (Eddy/Rivas Lab) | [Code](https://github.com/EddyRivasLab/infernal) · [Paper](https://doi.org/10.1093/bioinformatics/btt509) · BSD-3-Clause · [fastbio](tools/infernal-fast/README.md) |
| [**Bowtie 2**](https://github.com/BenLangmead/bowtie2) (`bowtie2` / `bowtie2-build` v2.4.2) | Ben Langmead & Steven L. Salzberg (Johns Hopkins) | [Code](https://github.com/BenLangmead/bowtie2) · [Paper](https://doi.org/10.1038/nmeth.1923) · GPL-3.0 · [fastbio](tools/bowtie2-fast/README.md) |
| [**MCL**](https://micans.org/mcl/) (14-137, Markov Cluster Algorithm) | Stijn van Dongen (EBI) | [Code](https://micans.org/mcl/) · [Paper](https://doi.org/10.1137/040608635) · GPL-3.0 · [fastbio](tools/mcl-fast/README.md) |
| [**Cutadapt**](https://github.com/marcelm/cutadapt) (3.1) | Marcel Martin (NBIS / SciLifeLab) | [Code](https://github.com/marcelm/cutadapt) · [Paper](https://doi.org/10.14806/ej.17.1.200) · MIT · [fastbio](tools/cutadapt-fast/README.md) |
| [**JET2**](http://www.lcqb.upmc.fr/JET2/) (2015) | Elodie Laine, Alessandra Carbone (JET2); Stefan Engelen, Ladislas A. Trojan, Sophie Sacquin-Mora, Richard Lavery & Alessandra Carbone (JET) | [Code](http://www.lcqb.upmc.fr/JET2/) · [JET2](https://doi.org/10.1371/journal.pcbi.1004580) · [JET](https://doi.org/10.1371/journal.pcbi.1000267) · Clean-room from papers (upstream: academic Java dist) · [fastbio](tools/jet2-fast/README.md) |
| [**BBTools BBDuk**](https://sourceforge.net/projects/bbmap/) (38.94) | Brian Bushnell (DOE Joint Genome Institute, LBNL) | [Code](https://sourceforge.net/projects/bbmap/) · [Paper](https://doi.org/10.1371/journal.pone.0185056) · BSD-3-Clause · [fastbio](tools/bbduk-fast/README.md) |
| [**Kaiju**](https://github.com/bioinformatics-centre/kaiju) (`kaiju`/`mkbwt`/`mkfmi`/`kaijuReport`) | Peter Menzel, Kim Lee Ng & Anders Krogh (Univ. of Copenhagen) | [Code](https://github.com/bioinformatics-centre/kaiju) · [Paper](https://doi.org/10.1038/ncomms11257) · GPL-3.0 · [fastbio](tools/kaiju-fast/README.md) |
| [**Picard**](https://github.com/broadinstitute/picard) (2.23.4, `MarkDuplicates`/`SortSam`/metrics) | Broad Institute | [Code](https://github.com/broadinstitute/picard) · MIT · [fastbio](tools/picard-fast/README.md) |
| [**BBTools BBMerge**](https://sourceforge.net/projects/bbmap/) (38.94) | Brian Bushnell, Jonathan Rood & Esther Singer (DOE JGI, LBNL) | [Code](https://sourceforge.net/projects/bbmap/) · [Paper](https://doi.org/10.1371/journal.pone.0185056) · BSD-3-Clause · [fastbio](tools/bbmerge-fast/README.md) |
| [**BEDOPS**](https://github.com/bedops/bedops) (2.4.1, `bedops`/`sort-bed`/`bedmap`/`closest-features`/`bedextract`) | Shane Neph, M. Scott Kuehn, Alex P. Reynolds, Eric Haugen, Robert E. Thurman, Audra K. Johnson, Eric Rynes, Matthew T. Maurano, Jeff Vierstra, Sean Thomas, Richard Sandstrom, Eric Humbert & John A. Stamatoyannopoulos | [Code](https://github.com/bedops/bedops) · [Paper](https://doi.org/10.1093/bioinformatics/bts277) · GPL-2.0 · [fastbio](tools/bedops-fast/README.md) |
| [**SeqKit**](https://github.com/shenwei356/seqkit) (v2.8.0, 16 FASTA/FASTQ subcommands) | Wei Shen, Botond Sipos & Liuyang Zhao | [Code](https://github.com/shenwei356/seqkit) · [Paper](https://doi.org/10.1002/imt2.191) · MIT · [fastbio](tools/seqkit-fast/README.md) |
| [**MUMmer**](https://github.com/mummer4/mummer) (3.22 / NUCmer 3.07, `mummer`/`nucmer`/`delta-filter`/`show-coords`/`show-snps`) | Stefan Kurtz, Adam Phillippy, Arthur L. Delcher, Michael Smoot, Martin Shumway, Corina Antonescu & Steven L. Salzberg | [Code](https://github.com/mummer4/mummer) · [Paper](https://doi.org/10.1186/gb-2004-5-2-r12) · Artistic / MIT clean-room · [fastbio](tools/mummer-fast/README.md) |
| [**Newick Utilities**](https://github.com/tjunier/newick_utils) (1.6, 12 `nw_*` phylogenetic tree tools) | Thomas Junier & Evgeny M. Zdobnov (Univ. of Geneva / SIB) | [Code](https://github.com/tjunier/newick_utils) · [Paper](https://doi.org/10.1093/bioinformatics/btq243) · BSD-3-Clause · [fastbio](tools/newick-utils-fast/README.md) |
| [**PHYLIP**](https://phylipweb.github.io/phylip/) (3.697, `neighbor`/`dnadist`/`protdist`/`seqboot`/`consense`) | Joseph Felsenstein (Univ. of Washington) | [Code](https://phylipweb.github.io/phylip/) · [Paper](https://doi.org/10.1111/j.1096-0031.1989.tb00562.x) · BSD-2-Clause / BSD-3-Clause · [fastbio](tools/phylip-fast/README.md) |
| [**BCFtools**](https://github.com/samtools/bcftools) (1.13, `view`/`stats`/`query`/`filter`/`sort`/`norm`/`concat`/`index`/`isec`/`reheader`) | Petr Danecek, James K. Bonfield, Jennifer Liddle, John Marshall, Valeriu Ohan, Martin O. Pollard, Andrew Whitwham, Thomas Keane, Shane A. McCarthy, Robert M. Davies & Heng Li | [Code](https://github.com/samtools/bcftools) · [Paper](https://doi.org/10.1093/gigascience/giab008) · MIT/Expat · [fastbio](tools/bcftools-fast/README.md) |
| [**FastME**](https://gite.lirmm.fr/atgc/FastME) (2.1.5, BioNJ/NJ/UNJ/TaxAdd, BalME/OLSME NNI & SPR, DNA/Protein distances & bootstrap) | Vincent Lefort, Richard Desper & Olivier Gascuel (LIRMM / CNRS) | [Code](https://gite.lirmm.fr/atgc/FastME) · [Paper](https://doi.org/10.1093/molbev/msv150) · GPL-3.0 · [fastbio](tools/fastme-fast/README.md) |
| [**VSEARCH**](https://github.com/torognes/vsearch) (2.21.1, derep, sort, FASTQ filter/merge/stats, `search_exact`, `usearch_global`, `cluster_*`) | Torbjørn Rognes, Tomás Flouri, Ben Nichols, Christopher Quince & Frédéric Mahé | [Code](https://github.com/torognes/vsearch) · [Paper](https://doi.org/10.7717/peerj.2584) · GPL-3.0 · [fastbio](tools/vsearch-fast/README.md) |
| [**Glimmer**](https://ccb.jhu.edu/software/glimmer/) (3.02, `glimmer3`/`build-icm`/`long-orfs`/`extract`/`multi-extract`) | Arthur L. Delcher, Kirsten A. Bratke, Edwin C. Powers & Steven L. Salzberg (JHU) | [Code](https://ccb.jhu.edu/software/glimmer/) · [Paper](https://doi.org/10.1093/bioinformatics/btm009) · Artistic / MIT clean-room · [fastbio](tools/glimmer3-fast/README.md) |
| [**FoldMason**](https://github.com/steineggerlab/foldmason) (`easy-msa`, `structuremsa`, `createdb`) | Cameron L. M. Gilchrist, Milot Mirdita & Martin Steinegger (Seoul National Univ.) | [Code](https://github.com/steineggerlab/foldmason) · [Paper](https://doi.org/10.1038/s41587-026-03030-6) · GPL-3.0 · [fastbio](tools/foldmason-fast/README.md) |
| [**Foldseek**](https://github.com/steineggerlab/foldseek) (`createdb`, `easy-search`, `search`, `convertalis`, `easy-cluster`, `cluster`) | Michel van Kempen, Stephanie S. Kim, Charlotte Tumescheit, Milot Mirdita, Jeongjae Lee, Cameron L. M. Gilchrist, Johannes Söding & Martin Steinegger | [Code](https://github.com/steineggerlab/foldseek) · [Paper](https://doi.org/10.1038/s41587-023-01773-0) · GPL-3.0 · [fastbio](tools/foldseek-fast/README.md) |
| [**HH-suite 3**](https://github.com/soedinglab/hh-suite) (3.3.0, `hhblits`/`hhsearch`) | Martin Steinegger, Markus Meier, Milot Mirdita, Harald Vöhringer, Stephan J. Haunsberger & Johannes Söding | [Code](https://github.com/soedinglab/hh-suite) · [Paper](https://doi.org/10.1186/s12859-019-3019-7) · GPL-3.0 · [fastbio](tools/hhsuite-fast/README.md) |
| [**DIAMOND**](https://github.com/bbuchfink/diamond) (2.1.24, `makedb`/`blastp`) | Benjamin Buchfink, Klaus Reuter & Hajk-Georg Drost | [Code](https://github.com/bbuchfink/diamond) · [Paper](https://doi.org/10.1038/s41592-021-01101-x) · GPL-3.0 · [fastbio](tools/diamond-fast/README.md) |
| [**IQ-TREE**](https://github.com/iqtree/iqtree2) (1.6.2, ML phylogenetics, `MFP`, `SH-aLRT`, `UFBoot`) | Bui Quang Minh, Heiko A. Schmidt, Olga Chernomor, Dominik Schrempf, Michael D. Woodhams, Arndt von Haeseler & Robert Lanfear | [Code](https://github.com/iqtree/iqtree2) · [Paper](https://doi.org/10.1093/molbev/msaa015) · GPL-2.0 · [fastbio](tools/iqtree-fast/README.md) |
| [**minimap2**](https://github.com/lh3/minimap2) (2.17, `map-ont`/`map-pb`/`map-hifi`/`sr`/`asm5`/`asm10`/`asm20`) | Heng Li | [Code](https://github.com/lh3/minimap2) · [Paper](https://doi.org/10.1093/bioinformatics/bty191) · MIT · [fastbio](tools/minimap2-fast/README.md) |
| [**NCBI BLAST+ (`tblastn`/`blastx`)**](https://blast.ncbi.nlm.nih.gov/) (2.9.0) | Stephen F. Altschul, Christiam Camacho, Thomas L. Madden, Alejandro A. Schäffer, Yi-Kuo Yu et al. (NCBI) | [Code](https://blast.ncbi.nlm.nih.gov/) · [Paper](https://doi.org/10.1186/1471-2105-10-421) · Public Domain / MIT · [fastbio](tools/tblastn-fast/README.md) |
| [**NCBI BLAST+ (`blastn`/`megablast`)**](https://blast.ncbi.nlm.nih.gov/) (2.9.0) | Stephen F. Altschul, Zheng Zhang, Aleksandr Morgulis, Christiam Camacho, Thomas L. Madden et al. (NCBI) | [Code](https://blast.ncbi.nlm.nih.gov/) · [Paper](https://doi.org/10.1089/10665270050081478) · Public Domain / MIT · [fastbio](tools/blastn-fast/README.md) |
| [**HMMER 3.4 (`phmmer`/`jackhmmer`)**](http://hmmer.org) (3.4) | Sean R. Eddy & HMMER development team (Eddy/Rivas Lab, Harvard) | [Code](https://github.com/EddyRivasLab/hmmer) · [Paper](https://doi.org/10.1371/journal.pcbi.1002195) · BSD-3-Clause · [fastbio](tools/jackhmmer-fast/README.md) |
| [**HMMER 3.4 (`nhmmer`/`hmmbuild`/`hmmalign`)**](http://hmmer.org) (3.4) | Travis J. Wheeler, Sean R. Eddy & HMMER development team (Eddy/Rivas Lab, Harvard) | [Code](https://github.com/EddyRivasLab/hmmer) · [Paper](https://doi.org/10.1093/bioinformatics/btt403) · BSD-3-Clause · [fastbio](tools/nhmmer-fast/README.md) |
| [**MEME Suite (`fimo`/`mast`)**](https://meme-suite.org/) (4.11.x) | Charles E. Grant, Timothy L. Bailey, William Stafford Noble & Michael Gribskov | [Code](https://meme-suite.org/) · [FIMO](https://doi.org/10.1093/bioinformatics/btr064) · [MAST](https://doi.org/10.1093/bioinformatics/14.1.48) · Clean-room MIT · [fastbio](tools/fimo-fast/README.md) |
| [**ViennaRNA (`RNAfold`/`RNAeval`)**](https://www.tbi.univie.ac.at/RNA/) (2.5.1) | Ronny Lorenz, Stephan H. Bernhart, Christian Höner zu Siederdissen, Hakim Tafer, Christoph Flamm, Peter F. Stadler & Ivo L. Hofacker (Univ. of Vienna) | [Code](https://github.com/ViennaRNA/ViennaRNA) · [Paper](https://doi.org/10.1186/1748-7188-6-26) · Clean-room MIT · [fastbio](tools/viennarna-fast/README.md) |
| [**NCBI BLAST+ (`psiblast`)**](https://blast.ncbi.nlm.nih.gov/) (2.9.0) | Stephen F. Altschul, Thomas L. Madden, Alejandro A. Schäffer, Jinghui Zhang, Zheng Zhang, Webb Miller & David J. Lipman (NCBI) | [Code](https://blast.ncbi.nlm.nih.gov/) · [Paper](https://doi.org/10.1093/nar/25.17.3389) · Public Domain / MIT · [fastbio](tools/psiblast-fast/README.md) |
| [**US-align**](https://zhanggroup.org/US-align/) (20220511, monomer/multimer/RNA) | Chengxin Zhang, Morgan Shine, Anna Marie Pyle & Yang Zhang | [Code](https://zhanggroup.org/US-align/) · [Paper](https://doi.org/10.1038/s41592-022-01585-1) · Clean-room MIT · [fastbio](tools/usalign-fast/README.md) |
| [**STAR**](https://github.com/alexdobin/STAR) (2.7.1a, spliced RNA-seq aligner) | Alexander Dobin, Carrie A. Davis, Felix Schlesinger, Jorg Drenkow, Chris Zaleski, Sonali Jha, Philippe Batut, Mark Chaisson & Thomas R. Gingeras | [Code](https://github.com/alexdobin/STAR) · [Paper](https://doi.org/10.1093/bioinformatics/bts635) · MIT · [fastbio](tools/star-fast/README.md) |
| [**RAxML**](https://github.com/stamatak/standard-RAxML) (8.2.12, ML phylogenetics & rapid bootstrap) | Alexandros Stamatakis | [Code](https://github.com/stamatak/standard-RAxML) · [Paper](https://doi.org/10.1093/bioinformatics/btu033) · GPL-3.0 / Clean-room MIT · [fastbio](tools/raxml-fast/README.md) |
| [**MetaBAT 2**](https://bitbucket.org/berkeleylab/metabat) (v2.11.2, metagenomic binning) | Dongwan D. Kang, Feng Li, Edward Kirton, Ashleigh Thomas, Rob Egan, Hong An & Zhong Wang (DOE JGI) | [Code](https://bitbucket.org/berkeleylab/metabat) · [Paper](https://doi.org/10.7717/peerj.7359) · Modified BSD / Clean-room MIT · [fastbio](tools/metabat2-fast/README.md) |
| [**MinCED**](https://github.com/ctSkennerton/minced) (0.4.2, CRISPR array detection) | Connor T. Skennerton (MinCED); Charles Bland, Teresa L. Ramsey, Fareedah Sabree, Micheal Lowe, Kyndall Brown, Nikos C. Kyrpides & Philip Hugenholtz (CRT) | [Code](https://github.com/ctSkennerton/minced) · [Paper](https://doi.org/10.1186/1471-2105-8-209) · GPL-3.0 / Clean-room MIT · [fastbio](tools/minced-fast/README.md) |
| [**PILER-CR**](https://www.drive5.com/pilercr/) (v1.06, CRISPR repeat finder) | Robert C. Edgar | [Code](https://www.drive5.com/pilercr/) · [Paper](https://doi.org/10.1186/1471-2105-8-18) · Public Domain / Clean-room MIT · [fastbio](tools/pilercr-fast/README.md) |
| [**PEAR**](https://cme.h-its.org/exelixis/web/software/pear/) (v0.9.2, paired-end read merger) | Jiajie Zhang, Kassian Kobert, Tomáš Flouri & Alexandros Stamatakis (HITS) | [Code](https://cme.h-its.org/exelixis/web/software/pear/) · [Paper](https://doi.org/10.1093/bioinformatics/btt593) · CC BY-NC-SA / Clean-room MIT · [fastbio](tools/pear-fast/README.md) |
| [**FASTA3 (`ssearch` / `fasta3`)**](https://github.com/wrpearson/fasta36) (v3.4t23, exact Smith-Waterman & FASTA search) | Temple F. Smith, Michael S. Waterman, William R. Pearson & David J. Lipman | [Code](https://github.com/wrpearson/fasta36) · [SW](https://doi.org/10.1016/0022-2836(81)90087-5) · [FASTA](https://doi.org/10.1073/pnas.85.8.2444) · Apache-2.0 / Clean-room MIT · [fastbio](tools/fasta3-fast/README.md) |
| [**Jellyfish**](https://github.com/gmarcais/Jellyfish) (2.3.0, multi-threaded k-mer counter) | Guillaume Marçais & Carl Kingsford | [Code](https://github.com/gmarcais/Jellyfish) · [Paper](https://doi.org/10.1093/bioinformatics/btr011) · GPL-3.0 / Clean-room MIT · [fastbio](tools/jellyfish-fast/README.md) |
| [**CCMpred**](https://github.com/soedinglab/CCMpred) (PLM coevolutionary contact prediction) | Stefan Seemayer, Markus Gruber & Johannes Söding | [Code](https://github.com/soedinglab/CCMpred) · [Paper](https://doi.org/10.1093/bioinformatics/btu500) · AGPL-3.0 / Clean-room MIT · [fastbio](tools/ccmpred-fast/README.md) |
| [**tRNAscan-SE**](http://lowelab.ucsc.edu/tRNAscan-SE/) (tRNA gene detection in genomes & metagenomes) | Todd M. Lowe & Sean R. Eddy | [Code](http://lowelab.ucsc.edu/tRNAscan-SE/) · [Paper](https://doi.org/10.1093/nar/25.5.955) · GPL-2.0 / Clean-room MIT · [fastbio](tools/trnascan-fast/README.md) |
| [**HBPLUS**](https://www.ebi.ac.uk/thornton-srv/software/HBPLUS/) (v3.2, hydrogen-bond & non-bonded contact calculator) | Ian K. McDonald & Janet M. Thornton | [Code](https://www.ebi.ac.uk/thornton-srv/software/HBPLUS/) · [Paper](https://doi.org/10.1006/jmbi.1994.1334) · Academic / Clean-room MIT · [fastbio](tools/hbplus-fast/README.md) |
| [**MSMS**](https://ccsb.scripps.edu/msms/) (v2.6.1, rolling-probe SES/SAS molecular surface triangulation) | Michel F. Sanner, Arthur J. Olson & Jean-Claude Spehner (Scripps) | [Code](https://ccsb.scripps.edu/msms/) · [Paper](https://doi.org/10.1002/(SICI)1097-0282(199603)38:3%3C305::AID-BIP4%3E3.0.CO;2-Y) · Academic / Clean-room MIT · [fastbio](tools/msms-fast/README.md) |
| [**KMC**](https://github.com/refresh-bio/KMC) (3.0.0, `kmc`/`kmc_dump`/`kmc_tools` k-mer counting & algebra) | Marek Kokot, Maciej Długosz & Sebastian Deorowicz (REFRESH) | [Code](https://github.com/refresh-bio/KMC) · [Paper](https://doi.org/10.1093/bioinformatics/btx304) · GPL-3.0 / Clean-room MIT · [fastbio](tools/kmc-fast/README.md) |
| [**DIALIGN-T**](https://dialign-tx.gobics.de/) (v0.2.2, segment-based multiple sequence alignment) | Amarendran R. Subramanian, Michael Kaufmann & Burkhard Morgenstern | [Code](https://dialign-tx.gobics.de/) · [Paper](https://doi.org/10.1186/1748-7188-3-6) · LGPL-2.1 / Clean-room MIT · [fastbio](tools/dialignt-fast/README.md) |
| [**NCBI BLAST+ (`segmasker`/`dustmasker`)**](https://blast.ncbi.nlm.nih.gov/) (2.9.0, SEG & SDUST low-complexity masking) | John C. Wootton, Scott Federhen, Aleksandr Morgulis, E. Michael Gertz, Alejandro A. Schäffer & Richa Agarwala (NCBI) | [Code](https://blast.ncbi.nlm.nih.gov/) · [SEG](https://doi.org/10.1016/0097-8485(93)85006-X) · [SDUST](https://doi.org/10.1089/cmb.2006.13.1028) · Public Domain / MIT · [fastbio](tools/blastmask-fast/README.md) |
| [**NCBI BLAST+ (`tblastx`)**](https://blast.ncbi.nlm.nih.gov/) (2.9.0, 6-frame translated DNA search) | Stephen F. Altschul, Christiam Camacho, Thomas L. Madden, Alejandro A. Schäffer et al. (NCBI) | [Code](https://blast.ncbi.nlm.nih.gov/) · [Paper](https://doi.org/10.1186/1471-2105-10-421) · Public Domain / MIT · [fastbio](tools/tblastx-fast/README.md) |
| [**NCBI BLAST+ (`windowmasker`)**](https://blast.ncbi.nlm.nih.gov/) (2.9.0, genome repeat masking) | Aleksandr Morgulis, E. Michael Gertz, Alejandro A. Schäffer & Richa Agarwala (NCBI) | [Code](https://blast.ncbi.nlm.nih.gov/) · [Paper](https://doi.org/10.1093/bioinformatics/bti774) · Public Domain / MIT · [fastbio](tools/windowmasker-fast/README.md) |
| [**NCBI BLAST+ (`rpsblast`/`rpstblastn`/`makeprofiledb`)**](https://blast.ncbi.nlm.nih.gov/) (2.9.0, conserved domain PSSM search) | Aron Marchler-Bauer, Stephen F. Altschul, Christiam Camacho, Thomas L. Madden, Alejandro A. Schäffer et al. (NCBI) | [Code](https://blast.ncbi.nlm.nih.gov/) · [Paper](https://doi.org/10.1186/1471-2105-10-421) · Public Domain / MIT · [fastbio](tools/rpsblast-fast/README.md) |
| [**CDBFASTA / CDBYANK**](https://github.com/gpertea/cdbfasta) (v0.99 / v0.981, FASTA/FASTQ random-access indexing) | Geo Pertea (JHU / TIGR) | [Code](https://github.com/gpertea/cdbfasta) · Artistic / Clean-room MIT · [fastbio](tools/cdbfasta-fast/README.md) |
| [**NCBI BLAST+ (`makeblastdb`/`blastdbcmd`)**](https://blast.ncbi.nlm.nih.gov/) (2.9.0, BLAST database builder & extractor) | Christiam Camacho, George Coulouris, Vahram Avagyan, Ning Ma, Jason Papadopoulos, Kevin Bealer & Thomas L. Madden (NCBI) | [Code](https://blast.ncbi.nlm.nih.gov/) · [Paper](https://doi.org/10.1186/1471-2105-10-421) · Public Domain / MIT · [fastbio](tools/makeblastdb-fast/README.md) |
| [**PSIPRED**](https://github.com/psipred/psipred) (v4.0, `psipred`/`psipass2`/`seq2mtx`/`chkparse`) | David T. Jones (UCL) | [Code](https://github.com/psipred/psipred) · [Paper](https://doi.org/10.1006/jmbi.1999.3091) · Clean-room MIT (zero weights bundled) · [fastbio](tools/psipred-fast/README.md) |
| [**Bowtie 1**](https://github.com/BenLangmead/bowtie) (v0.12.7, `bowtie`/`bowtie-build` ungapped short-read aligner) | Ben Langmead, Cole Trapnell, Mihai Pop & Steven L. Salzberg | [Code](https://github.com/BenLangmead/bowtie) · [Paper](https://doi.org/10.1186/gb-2009-10-3-r25) · Artistic / Clean-room MIT · [fastbio](tools/bowtie1-fast/README.md) |
| [**NCBI BLAST+ (`deltablast`)**](https://blast.ncbi.nlm.nih.gov/) (2.9.0, domain-enhanced protein search) | Grzegorz M. Boratyn, Alejandro A. Schäffer, Richa Agarwala, Stephen F. Altschul, David J. Lipman & Thomas L. Madden (NCBI) | [Code](https://blast.ncbi.nlm.nih.gov/) · [Paper](https://doi.org/10.1186/1745-6150-7-12) · Public Domain / MIT · [fastbio](tools/deltablast-fast/README.md) |
| [**VarScan 2**](https://dkoboldt.github.io/varscan/) (v2.3.7, zero-JVM germline & somatic variant caller) | Daniel C. Koboldt, Qunyuan Zhang, David E. Larson, Dong Shen, Michael D. McLellan, Ling Lin, Christopher A. Miller, Elaine R. Mardis, Li Ding & Richard K. Wilson | [Code](https://dkoboldt.github.io/varscan/) · [Paper](https://doi.org/10.1101/gr.129684.111) · Clean-room MIT · [fastbio](tools/varscan-fast/README.md) |
| [**Velvet**](https://github.com/dzerbino/velvet) (v1.2.10, `velveth` & `velvetg` de Bruijn graph assembler) | Daniel R. Zerbino & Ewan Birney (EMBL-EBI) | [Code](https://github.com/dzerbino/velvet) · [Paper](https://doi.org/10.1101/gr.074492.107) · GPL-2.0 / Clean-room MIT · [fastbio](tools/velvet-fast/README.md) |
| [**IDBA-UD**](https://github.com/loneknightpy/idba) (v1.1.1, `idba_ud` & `fq2fa` iterative metagenomic assembler) | Yu Peng, Henry C. M. Leung, S. M. Yiu & Francis Y. L. Chin (HKU) | [Code](https://github.com/loneknightpy/idba) · [Paper](https://doi.org/10.1093/bioinformatics/bts174) · GPL-2.0 / Clean-room MIT · [fastbio](tools/idba-fast/README.md) |
| [**NCBI BLAST+ (`convert2blastmask` / `blast_formatter`)**](https://blast.ncbi.nlm.nih.gov/) (2.9.0) | Christiam Camacho, Thomas L. Madden et al. (NCBI) | [Code](https://blast.ncbi.nlm.nih.gov/) · [Paper](https://doi.org/10.1186/1471-2105-10-421) · Public Domain / MIT · [fastbio](tools/blastfmt-fast/README.md) |
| [**SOAPdenovo2**](https://github.com/aquaskyline/SOAPdenovo2) (v2.04, `SOAPdenovo-63mer` genome assembler) | Ruibang Luo, Binghang Liu, Yinlong Xie, Zhenyu Li, Weihua Huang, Jianying Yuan et al. (BGI) | [Code](https://github.com/aquaskyline/SOAPdenovo2) · [Paper](https://doi.org/10.1186/2047-217X-1-18) · GPL-3.0 / Clean-room MIT · [fastbio](tools/soapdenovo2-fast/README.md) |
| [**gffread / cuffcompare**](https://github.com/gpertea/gffread) (Cufflinks v2.2.1, GFF/GTF extraction & comparison) | Geo Pertea, Mihaela Pertea, Cole Trapnell et al. (JHU / Univ. of Washington) | [Code](https://github.com/gpertea/gffread) · [Paper](https://doi.org/10.12688/f1000research.23297.2) · MIT · [fastbio](tools/gffread-fast/README.md) |
| [**ABySS**](https://github.com/bcgsc/abyss) (v1.5.2, `ABYSS` de Bruijn graph assembler) | Jared T. Simpson, Kim Wong, Shaun D. Jackman, Jacqueline E. Schein, Steven J. M. Jones & İnanç Birol (BCGSC) | [Code](https://github.com/bcgsc/abyss) · [Paper](https://doi.org/10.1101/gr.089532.108) · GPL-3.0 / Clean-room MIT · [fastbio](tools/abyss-fast/README.md) |
| [**Cufflinks**](https://github.com/cole-trapnell-lab/cufflinks) (v2.2.1, transcript assembly & FPKM quantification) | Cole Trapnell, Brian A. Williams, Geo Pertea, Ali Mortazavi, Gordon Kwan, Marijke J. van Baren, Steven L. Salzberg, Barbara J. Wold & Lior Pachter | [Code](https://github.com/cole-trapnell-lab/cufflinks) · [Paper](https://doi.org/10.1038/nbt.1621) · Boost / Clean-room MIT · [fastbio](tools/cufflinks-fast/README.md) |
| [**GMAP / GSNAP**](http://research-pub.gene.com/gmap/) (2019-09-12, spliced cDNA & RNA-seq aligner) | Thomas D. Wu & Colin K. Watanabe (Genentech) | [Code](http://research-pub.gene.com/gmap/) · [Paper](https://doi.org/10.1093/bioinformatics/bti310) · Clean-room MIT · [fastbio](tools/gmap-fast/README.md) |
| [**Canu**](https://github.com/marbl/canu) (v1.4, long-read assembly pipeline) | Sergey Koren, Brian P. Walenz, Konstantin Berlin, Jason R. Miller, Nicholas H. Bergman & Adam M. Phillippy | [Code](https://github.com/marbl/canu) · [Paper](https://doi.org/10.1101/gr.215087.116) · GPL-2.0 / Apache-2.0 / Clean-room MIT · [fastbio](tools/canu-fast/README.md) |
| [**Cuffdiff / Cuffquant / Cuffnorm**](https://github.com/cole-trapnell-lab/cufflinks) (v2.2.1, differential expression suite) | Cole Trapnell, David G. Hendrickson, Martin Sauvageau, Loyal Goff, John L. Rinn & Lior Pachter | [Code](https://github.com/cole-trapnell-lab/cufflinks) · [Paper](https://doi.org/10.1038/nbt.2450) · Boost / Clean-room MIT · [fastbio](tools/cuffdiff-fast/README.md) |
| [**SGA**](https://github.com/jts/sga) (v0.10.13, string graph assembler) | Jared T. Simpson & Richard Durbin (Wellcome Sanger Institute) | [Code](https://github.com/jts/sga) · [Paper](https://doi.org/10.1101/gr.126953.111) · GPL-3.0 / Clean-room MIT · [fastbio](tools/sga-fast/README.md) |
| [**BamTools**](https://github.com/pezmaster31/bamtools) (v2.3.0, BAM stats/filter/convert/sort/coverage) | Derek W. Barnett, Erik K. Garrison, Aaron R. Quinlan, Michael P. Strömberg & Gabor T. Marth | [Code](https://github.com/pezmaster31/bamtools) · [Paper](https://doi.org/10.1093/bioinformatics/btr174) · MIT · [fastbio](tools/bamtools-fast/README.md) |
| [**SNAP**](https://github.com/amplab/snap) (v1.0beta.17, hash-table short-read aligner) | Matei Zaharia, William J. Bolosky, Kristal Curtis, Armando Fox, David Patterson et al. (UC Berkeley / Microsoft Research) | [Code](https://github.com/amplab/snap) · [Paper](https://arxiv.org/abs/1111.5572) · Apache-2.0 / Clean-room MIT · [fastbio](tools/snap-fast/README.md) |
| [**HMMER (`hmmbuild`/`hmmalign`/`hmmemit`)**](http://hmmer.org/) (3.4, profile builder, aligner & emitter) | Sean R. Eddy (HHMI / Harvard) | [Code](http://hmmer.org/) · [Paper](https://doi.org/10.1371/journal.pcbi.1002195) · BSD-3-Clause / Clean-room MIT · [fastbio](tools/hmmbuild-fast/README.md) |
| [**GCTA**](https://yanglab.westlake.edu.cn/software/gcta/) (v1.93.2 beta, GRM / PCA / MLMA) | Jian Yang, S. Hong Lee, Michael E. Goddard & Peter M. Visscher | [Code](https://yanglab.westlake.edu.cn/software/gcta/) · [Paper](https://doi.org/10.1016/j.ajhg.2010.11.011) · GPL-3.0 / Clean-room MIT · [fastbio](tools/gcta-fast/README.md) |
| [**HMMER (`phmmer`/`nhmmscan`/`hmmfetch`/`hmmstat`/`makehmmerdb`)**](http://hmmer.org/) (3.4) | Sean R. Eddy (HHMI / Harvard) | [Code](http://hmmer.org/) · [Paper](https://doi.org/10.1371/journal.pcbi.1002195) · BSD-3-Clause / Clean-room MIT · [fastbio](tools/phmmer-fast/README.md) |
| [**ufasta**](https://github.com/gmarcais/ufasta) (0.0.3, FASTA manipulation utilities) | Guillaume Marçais (CMU / UMD) | [Code](https://github.com/gmarcais/ufasta) · GPL-3.0 / Clean-room MIT · [fastbio](tools/ufasta-fast/README.md) |

</details>
