# fastbio

> **All credit belongs to the original authors 🙏**
> `fastbio` is provided purely for **convenience and runtime speed**. Every algorithm, model architecture, trained checkpoint, database, and scientific breakthrough accelerated here was created by the amazing original authors and research groups credited below — **thank you** for building and sharing these open-science tools with the community! Please cite the original papers and follow each upstream project's license whenever you use these tools.

**AI-accelerated native Rust, C, and CUDA rewrites of widely used bioinformatics and protein ML tools** — inspired by [**colabfold-cuda**](https://github.com/sokrypton/colabfold-cuda) by [Sergey Ovchinnikov](https://github.com/sokrypton), which sparked this effort by showing how far standalone, zero-bloat native ports can push scientific bioinformatics software.

## Check output parity and speed

**Does FastBio give me the same result?** The default parity check compares every byte of output, including headers, record order, spaces and final newlines. A `PASS` means the selected command matched on every file it tested.

### Try it on seven tiny FASTA files

From your FastBio checkout, run `./parity --build` once if you need the CPU tools. This needs Python 3.8+, Cargo, Bash and a C compiler. With the binaries installed, the checks run offline against [saved outputs from the original tools](tests/parity/README.md#references).

```bash
./parity                   # All six checks on seven files
./parity seqtk.clean       # One check
./parity seqkit ufasta     # Two tools
./parity --list            # See the exact commands
```

A complete pass reads **42/42 byte-identical · 61,670 bytes matched**. If a byte differs, the report names the file and shows the first difference.

### Check BLASTP, DIAMOND, FAMSA, CD-HIT and FastGZ

With independent originals on PATH, run `./parity extended --build` once, then `./parity extended`. Select a subset with `./parity blastp diamond cdhit`. The [nine additional checks](tests/parity/README.md#qualify-the-five-additional-tools) reuse the public inputs. They report **14 exact comparisons** separately from **7 lossless gzip round trips**. The default suite stays offline.

### Benchmark the FASTA files in your current folder

Install the originals you want to test (`seqtk`, `seqkit` or `ufasta`) on your `PATH`. From the checkout, save the runner's location with `export PARITY="$PWD/parity"`. Then run these one-liners from any data folder.

```bash
"$PARITY" seqtk --here --bench           # Both seqtk checks on all local FASTA files
"$PARITY" seqkit ufasta --here --bench   # Multiple tools
"$PARITY" --here --bench                 # All six checks
"$PARITY" seqtk --input reads.fa --bench # Just one file
```

`--here` reads plain FASTA files in the current folder only. `--bench` runs each original and FastBio side by side and checks the output every time. Each passing check shows the median time for each tool and the ratio **original time ÷ FastBio time**. For example, **2×** means FastBio took half the time. Tiny files mostly measure startup, so use representative files for speed tests.

If FastBio aliases hide your originals, add `--stock-dir /path/to/originals`. [See benchmark details, supported files and JSON output](tests/parity/README.md).

## Speedups

[Peak speedup chart](#peak-speedups) · [Performance guide](PERFORMANCE.md) · [Install a tool](#install-a-single-tool) · [Additional tools](ADDITIONAL.md) · [Licenses](NOTICE.md)

<sub>61 native tools and 10 Python runners. Select a tool for the full benchmark. Times read upstream → FastBio. CPU thread counts use <code>thr</code>, and <code>n/r</code> means upstream RAM was not recorded separately.</sub>

<table>
  <thead>
    <tr>
      <th align="left">Tool &amp; original authors</th>
      <th align="left">Speedup &amp; benchmark results</th>
    </tr>
  </thead>
  <tbody id="native-tools">
    <tr><th colspan="2" align="left"><a name="sequence-search-and-clustering"></a>Sequence search and clustering</th></tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/mmseqs-fast/README.md">mmseqs-fast</a></b><br><sub>MMseqs2 18-8cc5c (v0.3.0)<br>Martin Steinegger, Johannes Söding, and the MMseqs2 Development Team<br><a href="https://github.com/soedinglab/MMseqs2">Code</a> · <a href="https://doi.org/10.1038/nbt.3988">Paper 2017</a> · <a href="https://doi.org/10.1038/s41467-018-04964-5">Paper 2018</a> · <a href="https://github.com/soedinglab/MMseqs2/blob/master/LICENSE.md">MIT</a></sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-2-9-9-8x.svg" alt="2.9-9.8x"><br><sub>9.4–9.8× <code>linclust</code> · 3.9× <code>linsearch</code> · 1.37× <code>easy-cluster</code> (<code>pref2</code> 1.93×) vs v0.2</sub>
        <br><sub><b>Time</b> 7.31s → <b>0.75s</b> (344k <code>linclust</code>) · 3.08s → <b>2.25s</b> (<code>easy-cluster</code>)</sub>
        <br><sub><b>Memory</b> 618M → <b>407M</b> (−34% v0.2, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 32/32 CPU + 8/8 GPU · 31/31 tests · bit-exact</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-5-9-20-9x.svg" alt="5.9-20.9x"><br><sub>20.9× <code>search</code> pref1 (L4/L40; 11.8× A5000) · 5.9–6.4× <code>linclust</code> · 3.1–3.9× <code>cluster</code></sub>
        <br><sub><b>Time</b> 15.4s → <b>0.74s</b> (L4 pref1) · 15.4s → <b>2.62s</b> (<code>linclust</code>)</sub>
        <br><sub><b>Memory</b> <b>1.56G</b> VRAM (<code>--gpu 1</code> CUDA 13/12 <code>dlopen</code>)</sub>
        <br><sub><b>Parity</b> CPU=CU13=CU12 exact · ARI=1.0</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/diamond-fast/README.md">diamond-fast</a></b><br><sub>DIAMOND 2.1.24<br>Benjamin Buchfink, Klaus Reuter &amp; Hajk-Georg Drost<br><a href="https://github.com/bbuchfink/diamond">Code</a> · <a href="https://doi.org/10.1038/s41592-021-01101-x">Paper</a> · GPL-3.0</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-1-7-4-0x.svg" alt="1.7-4.0x"><br><sub>1.58× <code>--sensitive</code> (2.69× v0.1, seed 3.09×) · 1.55× default (16t, v0.2.0) · v0.3.0: 1.36× <code>--sens</code> (8t) · 1.35× def (1t) · SW 2.34× vs v0.2.0</sub>
        <br><sub><b>Time</b> 14.1s → <b>8.94s</b> (<code>--sens</code>) · 5.30s → <b>3.42s</b> (def)</sub>
        <br><sub><b>Memory</b> 1152M → <b>587M</b> <code>makedb</code> (−49%, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% SHA-256 bit-exact vs v0.1.0</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-5-7-15-4x.svg" alt="5.7-15.4x"><br><sub>15.36× <code>--sensitive</code> · 5.73× default vs 16t (49× vs 1t, L40; 11.7× L4; 9.9× A5000)</sub>
        <br><sub><b>Time</b> 35.2s → <b>2.29s</b> (L40 <code>--sens</code>) · 6.65s → <b>1.16s</b></sub>
        <br><sub><b>Memory</b> 966–1023M → <b>496–632M</b> + <b>0.57–0.68G</b> VRAM</sub>
        <br><sub><b>Parity</b> CPU=CU13=CU12 exact (L40/L4/A5000)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/cdhit-fast/README.md">cdhit-fast</a></b><br><sub>CD-HIT 4.8.1<br>Weizhong Li, Adam Godzik, Limin Fu, Beifang Niu, Zhengwei Zhu &amp; Sitao Wu<br><a href="https://github.com/weizhongli/cdhit">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btl158">Paper 2006</a> · <a href="https://doi.org/10.1093/bioinformatics/bts565">Paper 2012</a> · GPL-2.0</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-7-6x-geomean.svg" alt="7.6x geomean"><br><sub>1.8–15.9× matched (12t, L40) · up to 100.8× vs 1t</sub>
        <br><sub><b>Time</b> 16.6s → <b>2.72s</b> (sp100k c90 g1) · 9–16× at c50–70</sub>
        <br><sub><b>Memory</b> <b>4.5G</b> VRAM (sp100k)</sub>
        <br><sub><b>Parity</b> 12/12 + 18/18 byte-identical (incl. 10k aa reps)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-4-2x-geomean.svg" alt="4.2x geomean"><br><sub>17.2× <code>p_c90</code> · 8.6× <code>d_c95</code> (16t, v0.3.0: 2.06× 1t / 1.27× 16t vs v0.2.0)</sub>
        <br><sub><b>Time</b> 3.46s → <b>0.23s</b> (<code>p20k</code>) · 7.06s → <b>0.73s</b> (<code>d20k</code>)</sub>
        <br><sub><b>Memory</b> 385M → <b>247M</b> (<code>c90</code>) · 191M → <b>83M</b> (0 VRAM)</sub>
        <br><sub><b>Parity</b> 5/5 byte-identical vs stock <code>-T 1</code></sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/blastp-fast/README.md">blastp-fast</a></b><br><sub>NCBI BLAST+ 2.9.0<br>Stephen F. Altschul, Warren Gish, Webb Miller, Eugene W. Myers, David J. Lipman, Christiam Camacho, George Coulouris, Vahram Avagyan, Ning Ma, Jason Papadopoulos, Kevin Bealer, Thomas L. Madden, Alejandro A. Schäffer, and Yi-Kuo Yu<br><a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1016/S0022-2836(05)80360-2">Paper 1990</a> · <a href="https://doi.org/10.1186/1471-2105-10-421">Paper 2009</a> · Public Domain (US Government Work / CC0-1.0)</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-4-7-52-4x.svg" alt="4.7-52.4x"><br><sub>4.7–4.9× 100q · 6.6× 500q (8.3× 44k-aa) · 52.4× RTX 5090</sub>
        <br><sub><b>Time</b> 36.3s → <b>7.38s</b> (100q L40) · 1710s → <b>258s</b> (500q)</sub>
        <br><sub><b>Memory</b> 0.35G → <b>0.84G</b> RAM + <b>0.52G</b> VRAM (−5.6×)</sub>
        <br><sub><b>Parity</b> 100% byte-identical <code>cmp</code> (34/34 verified)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-1-1-2-4x.svg" alt="1.1-2.4x"><br><sub>1.69× <code>sprot100k</code> (16t) · 1.58× (8t) · v0.3.0: 1.01–1.02× (−2M RSS) vs v0.2.0</sub>
        <br><sub><b>Time</b> 20.77s → <b>14.66s</b> (500q, 8t) · <b>1.67s</b> (100q, 16t)</sub>
        <br><sub><b>Memory</b> 45M (500q) · 27.5M → <b>25.5M</b> (1t, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% byte-identical <code>cmp</code> (1t=16t=stock)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/psiblast-fast/README.md">psiblast-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>psiblast</code>)<br>Stephen F. Altschul, Thomas L. Madden, Alejandro A. Schäffer, Jinghui Zhang, Zheng Zhang, Webb Miller &amp; David J. Lipman (NCBI)<br><a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1093/nar/25.17.3389">Paper</a> · Public Domain / MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-2-5-3-6x.svg" alt="2.5-3.6x"><br><sub>3.61× R1 / 2.93× R3 (50k) · 3.06× R3 (100q × 575k Swiss-Prot 16t, default CPU) · v0.2.0: 2.64× q20 R3 / 2.58× R1 (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 169.8s → <b>55.4s</b> (100q R3) · 13.7s → <b>3.8s</b> (50k R1)</sub>
        <br><sub><b>Memory</b> 747 KB bin (valid <code>-out_ascii_pssm</code>, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 98.6–99.7% R1 (r=0.998+) · 91.4% R3 · 1t=16t</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-2-6x.svg" alt="2.6x"><br><sub>2.60× R3 L40 (100q × 575k Swiss-Prot; L4/L40/RTX PRO 6000 verified)</sub>
        <br><sub><b>Time</b> 169.8s → <b>65.3s</b> (100q R3 L40)</sub>
        <br><sub><b>Memory</b> <b>~0.40G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> CPU=CU13=CU12 exact (v4/v5 DB &amp; PSSM)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/deltablast-fast/README.md">deltablast-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>deltablast</code>; completes 100% BLAST+!)<br>Grzegorz M. Boratyn, Alejandro A. Schäffer, Richa Agarwala, Stephen F. Altschul, David J. Lipman &amp; Thomas L. Madden (NCBI)<br><a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1186/1745-6150-7-12">Paper</a> · Public Domain / MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-2-2-14-1x.svg" alt="2.2-14.1x"><br><sub>14.07× vs 1t / 2.84–3.46× vs 16t (100k DB) · 3.16× 2-iter · 2.19× 575k · v0.2.0: 1.43× 2-iter (16t) · 1.22× (8t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 40.23s/8.11s → <b>2.86s</b> (q50) · 69.00s → <b>19.95s</b> (q500)</sub>
        <br><sub><b>Memory</b> 95M → <b>165M</b> RAM (0 VRAM, AVX-512 / AVX2)</sub>
        <br><sub><b>Parity</b> 96.8–97.0% rec (r=0.995) · 98.1% domain rec</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-2-8-2-9x.svg" alt="2.8-2.9x"><br><sub>2.93× L40 / 2.82× A5000 vs 1t (1-CPU Slurm cgroup)</sub>
        <br><sub><b>Time</b> 40.23s → <b>13.73s</b> (L40) · <b>14.25s</b> (A5000)</sub>
        <br><sub><b>Memory</b> <b>0.41–0.60G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> 100% SHA-256 CPU=L40=A5000 CU13=CU12</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/rpsblast-fast/README.md">rpsblast-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>rpsblast</code> / <code>rpstblastn</code> / <code>makeprofiledb</code>)<br>Aron Marchler-Bauer, Stephen F. Altschul, Christiam Camacho, Thomas L. Madden, Alejandro A. Schäffer et al. (NCBI)<br><a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1186/1471-2105-10-421">Paper</a> · Public Domain / MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-12-3-15-8x.svg" alt="12.3-15.8x"><br><sub>15.8× <code>rpsblast</code> 2k · 15.6× 10k · 12.3× <code>rpstblastn</code> 6-frame (16t, default CPU) · v0.2.0: 1.17× <code>rpstblastn</code> (8t/16t) · 1.11× 5k (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 55.30s → <b>3.54s</b> (10k) · 11.08s → <b>0.90s</b> (<code>rpstblastn</code>)</sub>
        <br><sub><b>Memory</b> 56M → <b>82M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> 97.5–99.2% rec (r=0.996–1.0) · <code>makeprofiledb</code> 100% exact</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-7-7-9-5x.svg" alt="7.7-9.5x"><br><sub>9.53× L40 10k · 9.47× L40 <code>rpstblastn</code> · 8.6–9.3× A5000</sub>
        <br><sub><b>Time</b> 55.30s → <b>5.80s</b> (L40) · 11.08s → <b>1.17s</b> (L40)</sub>
        <br><sub><b>Memory</b> <b>0.33–0.58G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> 100% SHA-256 CPU=L40=A5000 CU13=CU12</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/fasta3-fast/README.md">fasta3-fast</a></b><br><sub>FASTA3 v3.4t23 (<code>ssearch</code> / <code>fasta3</code>)<br>Temple F. Smith, Michael S. Waterman, William R. Pearson &amp; David J. Lipman<br><a href="https://github.com/wrpearson/fasta36">Code</a> · <a href="https://doi.org/10.1016/0022-2836(81)90087-5">SW</a> · <a href="https://doi.org/10.1073/pnas.85.8.2444">FASTA</a> · Apache-2.0 / Clean-room MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-14-8-330-5x.svg" alt="14.8-330.5x"><br><sub>330.5× vs 1t / 169.0× vs 16t <code>ssearch</code> (20×10k BL50) · 96.0× DNA <code>-n</code> · 14.8× <code>fasta</code> · v0.2.0: 1.41× DNA (16t) · 1.12× <code>fasta</code> (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 241.0s → <b>0.73s</b> (16t) · 48.8s → <b>0.51s</b> (DNA <code>-n</code>)</sub>
        <br><sub><b>Memory</b> <b>18.5M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> 100.00% exact raw SW (BL50/BL62/PAM250/DNA)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-76-1-83-4x.svg" alt="76.1-83.4x"><br><sub>83.4× A5000 · 82.9× A40 · 76.1× L40 vs 1t (exact SW 20×10k BL50)</sub>
        <br><sub><b>Time</b> 241.0s → <b>2.89s</b> (A5000) · <b>2.91s</b> (A40) · <b>3.17s</b> (L40)</sub>
        <br><sub><b>Memory</b> <b>0.26–0.53G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> 11-way CPU=CU13=CU12 byte-exact</sub>
      </td>
    </tr>
    <tr><th colspan="2" align="left"><a name="structure-search-and-alignment"></a>Structure search and alignment</th></tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/foldseek-fast/README.md">foldseek-fast</a></b><br><sub>Foldseek (v0.3.0)<br>Michel van Kempen, Stephanie S. Kim, Charlotte Tumescheit, Milot Mirdita, Jeongjae Lee, Cameron L. M. Gilchrist, Johannes Söding &amp; Martin Steinegger<br><a href="https://github.com/steineggerlab/foldseek">Code</a> · <a href="https://doi.org/10.1038/s41587-023-01773-0">Paper</a> · GPL-3.0</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-2-3-12-5x.svg" alt="2.3-12.5x"><br><sub>15.0× <code>cluster</code> (1.76× v0.2) · 12.25× <code>easy-cluster</code> · 7.56× <code>easy-search</code> (8t)</sub>
        <br><sub><b>Time</b> 3.15s → <b>0.21s</b> (<code>cluster</code>) · 1.21s → <b>0.16s</b> (<code>k-mer</code>)</sub>
        <br><sub><b>Memory</b> 861M → <b>12M</b> RAM (−72×, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% SHA-256 bit-exact vs v0.2.0 (1t=8t=16t)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-8-0-23-9x.svg" alt="8.0-23.9x"><br><sub>23.9× vs stock / 9.7× vs v0.1 (195k CATH50) · 11.1× <code>cluster -tm 0.5</code></sub>
        <br><sub><b>Time</b> 48.5s → <b>1.82–2.03s</b> (L4/L40/A5000 ungapped)</sub>
        <br><sub><b>Memory</b> <b>0.52–0.76G</b> VRAM (−8.3×, <code>--gpu 1</code>)</sub>
        <br><sub><b>Parity</b> CPU=CU13=CU12 exact (incl. TM+LDDT+CIGAR)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/foldmason-fast/README.md">foldmason-fast</a></b><br><sub>FoldMason (v0.3.0)<br>Cameron L. M. Gilchrist, Milot Mirdita &amp; Martin Steinegger (Seoul National Univ.)<br><a href="https://github.com/steineggerlab/foldmason">Code</a> · <a href="https://doi.org/10.1038/s41587-026-03030-6">Paper</a> · GPL-3.0</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-3-0-58-0x.svg" alt="3.0-58.0x"><br><sub>24.0× <code>easy5</code> (3.0× v0.2) · 15.1× <code>hom200</code> · 2.54× <code>ref3</code> (16t, v0.3.0)</sub>
        <br><sub><b>Time</b> 0.24s → <b>0.01s</b> (<code>easy5</code>) · 3.32s → <b>0.22s</b> (<code>hom200</code>)</sub>
        <br><sub><b>Memory</b> 1124M → <b>5.0M</b> RAM (−225×, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% BYTE-EXACT vs v0.2.0 (1t=16t)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-7-6-14-3x.svg" alt="7.6-14.3x"><br><sub>13.7× L4 / 11.8× L40 (<code>cath_800</code>, 337 GCUPS) · 14.3× <code>--refine-iters 5</code></sub>
        <br><sub><b>Time</b> 24.0s → <b>1.75s</b> (L4) · 17.9s → <b>1.51s</b> (L40)</sub>
        <br><sub><b>Memory</b> 643–1206M → <b>182M</b> + <b>0.20–0.43G</b> VRAM</sub>
        <br><sub><b>Parity</b> CPU=CU13=CU12 exact (IEEE-754 LDDT)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/tmalign-fast/README.md">tmalign-fast</a></b><br><sub>TM-align 20190822 (v0.2.0)<br>Yang Zhang &amp; Jeffrey Skolnick<br><a href="https://zhanggroup.org/TM-align/">Code</a> · <a href="https://doi.org/10.1093/nar/gki524">Paper</a> · TM-align permissive notice</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-24-31x.svg" alt="24-31x"><br><sub>vs serial TMalign · FP64-bound (A5000)</sub>
        <br><sub><b>Time</b> 1415.7s → <b>45.3s</b> (4,950 pairs, A5000)</sub>
        <br><sub><b>Memory</b> 26M → <b>155M</b> RAM + 0.40G VRAM</sub>
        <br><sub><b>Parity</b> 4,950/4,950 byte-identical</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-134-137x.svg" alt="134-137x"><br><sub>128 thr · +1.43× 1v200 / +1.38× ava32 (v0.2)</sub>
        <br><sub><b>Time</b> 1415.7s → <b>10.4s</b> (4,950 pairs) · 0.20→<b>0.14s</b> (1v200)</sub>
        <br><sub><b>Memory</b> 30M → <b>3M</b> ava32 (−10×, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% byte-identical (TM, RMSD, alignment)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/usalign-fast/README.md">usalign-fast</a></b><br><sub>US-align 20220511 (v0.2.0)<br>Chengxin Zhang, Morgan Shine, Anna Marie Pyle &amp; Yang Zhang<br><a href="https://zhanggroup.org/US-align/">Code</a> · <a href="https://doi.org/10.1038/s41592-022-01585-1">Paper</a> · Clean-room MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-25-3-75-7x.svg" alt="25.3-75.7x"><br><sub>75.7× 100×100 (+1.29× v0.2, −45% RSS) · 25.3× multimer</sub>
        <br><sub><b>Time</b> 146.1s → <b>1.93s</b> (4,950 pairs) · 9.68s → <b>0.13s</b> (SCOPe)</sub>
        <br><sub><b>Memory</b> <b>2–9M</b> RAM (651 KB bin, 0 VRAM)</sub>
        <br><sub><b>Parity</b> r=0.9994 (|ΔTM|=0.00056) · exact Hungarian chains</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-19-7-56-0x.svg" alt="19.7-56.0x"><br><sub>56.0× L40 · 41.3× A5000 · 31.8× A40 · 19.7× L4 (4,950 pairs, CUDA 13/12)</sub>
        <br><sub><b>Time</b> 146.1s → <b>2.61s</b> (L40) · <b>3.54s</b> (A5000)</sub>
        <br><sub><b>Memory</b> 180M RSS (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> CPU=CU13=CU12 exact (L40/A5000/A40/L4)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/lolalign-fast/README.md">lolalign-fast</a></b><br><sub>Foldseek <code>463739e</code><br>Lasse Reifenrath, Michel van Kempen, Gyuri Kim, Sukhwan Kim, Milad Radnezhad, Milot Mirdita, Martin Steinegger &amp; Johannes Söding<br><a href="https://github.com/steineggerlab/foldseek">Code</a> · <a href="https://doi.org/10.1038/s41592-026-03249-w">Paper</a> · GPL-3.0</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-1-7-2-7x.svg" alt="1.7-2.7x"><br><sub>vs Foldseek 16 thr (no upstream GPU) · A5000 / L4</sub>
        <br><sub><b>Time</b> 449.4s → <b>166.5s</b> (250,000 pairs, A5000)</sub>
        <br><sub><b>Memory</b> 612M → <b>905M</b> RAM + 14.0G VRAM</sub>
        <br><sub><b>Parity</b> 250,000/250,000 rows identical</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-1-2-2-6x.svg" alt="1.2-2.6x"><br><sub>16 thr vs Foldseek <code>--alignment-type 3</code> · 1 thr 1.17× · v0.2.0: 1.11× (1t) · 1.09× (8t/16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 449.4s → <b>363.1s</b> (250,000 pairs, 16 thr)</sub>
        <br><sub><b>Memory</b> 612M → <b>704M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% row-identical (LoLscore, prob, alignment)</sub>
      </td>
    </tr>
    <tr><th colspan="2" align="left"><a name="enzymes-and-binding-sites"></a>Enzymes and binding sites</th></tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/catapro-fast/README.md">catapro-fast</a></b><br><sub>CataPro <code>680aae1</code><br>Zechen Wang et al. (Shandong Univ.); Elnaggar et al. (Rostlab); Edwards et al.<br><a href="https://github.com/zchwang/CataPro">Code</a> · <a href="https://doi.org/10.1038/s41467-025-58038-4">Paper</a> · <a href="https://huggingface.co/Rostlab/prot_t5_xl_half_uniref50-enc">ProtT5</a> · <a href="https://huggingface.co/laituan245/molt5-base-smiles2caption">MolT5</a> · MIT</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-88-4x-gpu.svg" alt="88.4x GPU"><br><sub>461–3,537× vs CPU</sub>
        <br><sub><b>Time</b> 58.7s → <b>0.84s</b> (256 pairs)</sub>
        <br><sub><b>Memory</b> 5.10G → <b>3.55G</b> VRAM (−30%)</sub>
        <br><sub><b>Parity</b> r = 0.99999996</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-7-3-56x.svg" alt="7.3-56x"><br><sub>CPU · 1.8× Ref GPU · v0.2.0: −32% RSS (1t) · 1.19× AVX2 SIMD (1t) · 1.08× OpenBLAS (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 5.97s (5) → <b>10.5s</b> (64 pairs)</sub>
        <br><sub><b>Memory</b> n/r → <b>~4G</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> r = 1.000000 (FP32)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/enzymm-fast/README.md">enzymm-fast</a></b><br><sub>EnzyMM v0.3.1<br>Raymund E. Hackett (LUMC) &amp; M-CSA / Jess authors<br><a href="https://github.com/RayHackett/enzymm">Code</a> · <a href="https://doi.org/10.64898/2026.02.10.705182">Paper</a> · <a href="https://www.ebi.ac.uk/thornton-srv/m-csa/">M-CSA</a> · MIT</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-656x.svg" alt="656x"><br><sub>1 thr · 44.9× (64 thr)</sub>
        <br><sub><b>Time</b> 392s / 26.8s → <b>0.66s</b> (165 PDB)</sub>
        <br><sub><b>Memory</b> 0 → <b>1.56G</b> VRAM</sub>
        <br><sub><b>Parity</b> 411/411 bit-exact</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-300x.svg" alt="300x"><br><sub>1 thr · 20.5× (64 thr) · v0.2.0: 1.15× search (1t) · 1.05× (8t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 392s / 26.8s → <b>1.31s</b> (64 thr)</sub>
        <br><sub><b>Memory</b> n/r → <b>~256M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> 411/411 bit-exact</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/squidly-fast/README.md">squidly-fast</a></b><br><sub>Squidly <code>d4b102c</code> + ESM-2 3B<br>WRiegs et al. (Squidly) &amp; Zeming Lin et al. (Meta FAIR, ESM-2)<br><a href="https://github.com/WRiegs/Squidly">Code</a> · <a href="https://www.biorxiv.org/content/10.1101/2025.06.13.659624v1">Paper</a> · <a href="https://www.science.org/doi/10.1126/science.ade2574">ESM-2</a> · MIT</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-approx-53x.svg" alt="~53x"><br><sub>e2e · 4.1× less VRAM</sub>
        <br><sub><b>Time</b> 132s (2) → <b>4.79s</b> (4 seq)</sub>
        <br><sub><b>Memory</b> ~25G → <b>6.16G</b> VRAM (−75%)</sub>
        <br><sub><b>Parity</b> r = 0.99999985, 4/4</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/neutral-cpu-fallback.svg" alt="CPU fallback"><br><sub>8 thr (OpenBLAS) · v0.2.0: 5.59× ESM2 / 5.42× e2e (8t) · 4.24× (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> <b>7.05s</b> ESM2 + 0.06s heads</sub>
        <br><sub><b>Memory</b> 0 VRAM (OpenBLAS)</sub>
        <br><sub><b>Parity</b> Exact FP32 path</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/fpocket-fast/README.md">fpocket-fast</a></b><br><sub>fpocket 4.0 (v0.2.0)<br>Vincent Le Guilloux, Peter Schmidtke &amp; Pierre Tufféry<br><a href="https://github.com/Discngine/fpocket">Code</a> · <a href="https://doi.org/10.1186/1471-2105-10-168">Paper</a> · MIT</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-132x.svg" alt="132x"><br><sub>150-PDB cohort (H200)</sub>
        <br><sub><b>Time</b> 425.1s → <b>3.23s</b> (150 PDB)</sub>
        <br><sub><b>Memory</b> <b>592M</b> VRAM</sub>
        <br><sub><b>Parity</b> 150/150 top pockets · 4,828/4,828 scores</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-14-4-395x.svg" alt="14.4-395x"><br><sub>1 thr 14.4× · 16 thr 62× (20p) / 395× (150p)</sub>
        <br><sub><b>Time</b> 5.60s → <b>0.09s</b> (20p, 16t) · 525.7s → <b>1.33s</b> (150p)</sub>
        <br><sub><b>Memory</b> 0 VRAM (zero-Qhull)</sub>
        <br><sub><b>Parity</b> Exact score &amp; druggability vs fpocket 4.0</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/allmetal3d-fast/README.md">allmetal3d-fast</a></b><br><sub>AllMetal3D v0.7.3<br>Simon L. Dürr &amp; Ursula Rothlisberger (LCBC, EPFL)<br><a href="https://lcbc-epfl.github.io/allmetal3d/">Code</a> · <a href="https://doi.org/10.1101/2025.02.05.636627">Paper</a> · MIT</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-13-9x.svg" alt="13.9x"><br><sub>e2e (RTX 5090)</sub>
        <br><sub><b>Time</b> 169s → <b>12.1s</b> (5 PDB, 246 box)</sub>
        <br><sub><b>Memory</b> n/r → <b>2.41G</b> VRAM (no cuFFT)</sub>
        <br><sub><b>Parity</b> r = 1.0000 (&lt;2.4e-6)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-56-6x.svg" alt="56.6x"><br><sub>vs PyTorch CPU · v0.2.0: 1.73× wall / 1.85× infer (16t) · 1.72× (8t) vs v0.1.0</sub>
        <br><sub><b>Time</b> Upstream fails → <b>1.19 box/s</b></sub>
        <br><sub><b>Memory</b> n/r → <b>~1G</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> r = 1.0000 (2.2e-7)</sub>
      </td>
    </tr>
    <tr><th colspan="2" align="left"><a name="protein-structure-and-energetics"></a>Protein structure and energetics</th></tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/dssp-fast/README.md">dssp-fast</a></b><br><sub>DSSP 2.0.4<br>Wolfgang Kabsch &amp; Christian Sander (algorithm); Maarten L. Hekkelman (DSSP 2.x); Wouter G. Touw, Robbie P. Joosten, Gert Vriend et al. (PDB-REDO)<br><a href="https://github.com/PDB-REDO/dssp">Code</a> · <a href="https://doi.org/10.1002/bip.360221211">Paper</a> · <a href="https://doi.org/10.1093/nar/gku1028">Databanks</a> · BSL-1.0</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-40-49x.svg" alt="40-49x"><br><sub>1,393 PDB · 16 thr (10–13× vs 16 parallel mkdssp)</sub>
        <br><sub><b>Time</b> 80.0s → <b>1.64s</b> (1,393 PDB, A5000)</sub>
        <br><sub><b>Memory</b> 15M/proc → <b>571M</b> RAM + 0.29G VRAM</sub>
        <br><sub><b>Parity</b> 1,346/1,346 byte-identical</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-16-27x.svg" alt="16-27x"><br><sub>vs mkdssp 2.0.4 (16t) · v0.2.0 +17% wall / −14% acc</sub>
        <br><sub><b>Time</b> 0.21s → <b>0.18s</b> (250 PDB, 16t) · 2.89s → <b>2.55s</b> (1t)</sub>
        <br><sub><b>Memory</b> 14M/proc → <b>5.0M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% byte-identical (SS, H-bond, ACC)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/psipred-fast/README.md">psipred-fast</a></b><br><sub>PSIPRED v4.0 (<code>psipred</code>/<code>psipass2</code>/<code>seq2mtx</code>/<code>chkparse</code>)<br>David T. Jones (UCL)<br><a href="https://github.com/psipred/psipred">Code</a> · <a href="https://doi.org/10.1006/jmbi.1999.3091">Paper</a> · Clean-room MIT (zero weights bundled)</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-27-5-526-5x.svg" alt="27.5-526.5x"><br><sub>526.5× 100-prot · 124× single 2,432aa · 27.5–48.5× single (16t, default CPU) · v0.2.0: 1.43× 100p / 1.18× 1000p (1t) · 1.12× (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 68.45s → <b>0.13s</b> (100p) · 3.72s → <b>0.03s</b> (2432aa)</sub>
        <br><sub><b>Memory</b> 15M → <b>22M</b> RAM (0 VRAM, 0 weights bundled)</sub>
        <br><sub><b>Parity</b> 100/100 BYTE-EXACT (<code>Q3=1.0000</code>, <code>0.000</code> diff)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-85-6-152-1x.svg" alt="85.6-152.1x"><br><sub>152.1× A5000 (100p) · <b>582k aa/s</b> on 5k prot (2.36× faster than 16t CPU!)</sub>
        <br><sub><b>Time</b> 68.45s → <b>0.45s</b> (100p) · 7.71s → <b>3.26s</b> (5k A5k)</sub>
        <br><sub><b>Memory</b> <b>0.12–0.17G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> 301,583/301,583 Q3=100% · CU13==CU12 exact</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><b><a href="tools/freesasa-fast/README.md">freesasa-fast</a></b><br><sub>FreeSASA 2.2.1<br>Simon Mitternacht<br><a href="https://github.com/mittinatten/freesasa">Code</a> · <a href="https://doi.org/10.12688/f1000research.7931.1">Paper</a> · MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-5-1-64-2x.svg" alt="5.1-64.2x"><br><sub>55.2× 1brs LR · 1.34× v0.1 100p LR (1t) · 1.30× 16t · v0.2.0</sub>
        <br><sub><b>Time</b> 1.66s → <b>1.24s</b> (100p 1t) · 129ms → <b>99.5ms</b> (16t)</sub>
        <br><sub><b>Memory</b> 28M → <b>2–14M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> SR 0.0 diff · LR rel 5.6e-8 · 1t=16t exact</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/hbplus-fast/README.md">hbplus-fast</a></b><br><sub>HBPLUS v3.2 (v0.2.0)<br>Ian K. McDonald &amp; Janet M. Thornton<br><a href="https://www.ebi.ac.uk/thornton-srv/software/HBPLUS/">Code</a> · <a href="https://doi.org/10.1006/jmbi.1994.1334">Paper</a> · Academic / Clean-room MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-29-9-62-0x.svg" alt="29.9-62.0x"><br><sub>62.0× 200-PDB · +2.08× LARGE32 <code>.nb2</code> · +1.75× <code>.hb2</code> (v0.2)</sub>
        <br><sub><b>Time</b> 3.10s → <b>0.05s</b> (200 PDB) · 0.98s → <b>0.03s</b> (<code>7ua3A</code>)</sub>
        <br><sub><b>Memory</b> 18M → <b>11.2M</b> RAM (0 VRAM, no static atom cap)</sub>
        <br><sub><b>Parity</b> 98.6–100% HB F1 (0.000 Å MAE) · 99.97–100% <code>-N</code> F1</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-2-6-5-7x.svg" alt="2.6-5.7x"><br><sub>5.7× A5000 <code>7ua3A -N</code> · 2.6× 200-PDB batch (handles 2.09M contacts where stock crashes)</sub>
        <br><sub><b>Time</b> 3.18s → <b>0.56s</b> (<code>7ua3A -N</code> A5000)</sub>
        <br><sub><b>Memory</b> <b>6–377M</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> 100% bit-exact CPU=L40=A5000 CU13=CU12</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><b><a href="tools/propka-fast/README.md">propka-fast</a></b><br><sub>PROPKA 3.5.1<br>Jan H. Jensen, Mats H. M. Olsson, Chresten R. Søndergaard, Michal Rostkowski, Hui Li, Andrew D. Robertson &amp; Delphine C. Bas<br><a href="https://github.com/jensengroup/propka">Code</a> · <a href="https://doi.org/10.1021/ct100578z">Paper</a> · LGPL-2.1</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-29-5-956x.svg" alt="29.5-956x"><br><sub>104.7× 1brs cold · 1.20× v0.1 compute · 50p 16t −16% RSS · v0.2.0</sub>
        <br><sub><b>Time</b> 2.78s → <b>0.0265s</b> (1brs) · 65.7ms → <b>61.8ms</b> (50p, 16t)</sub>
        <br><sub><b>Memory</b> 32M → <b>6.1M</b> (−12%) · 78M → <b>65M</b> (50p, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 5/5 + 50/50 byte-exact <code>.pka</code> (1t=16t)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/fieldtools-fast/README.md">fieldtools-fast</a></b><br><sub>FieldTools (2024)<br>Hira Jabeen, Michael Beer, James Spencer, Marc W. van der Kamp, H. Adrian Bunzel &amp; Adrian J. Mulholland<br><a href="https://github.com/bunzela/FieldTools">Code</a> · <a href="https://doi.org/10.1021/acscatal.3c05302">Paper</a> · MIT</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-5-8-360x-gpu.svg" alt="5.8-360x GPU"><br><sub>vs Python · CUDA init bound</sub>
        <br><sub><b>Time</b> 5.14s / 425s → <b>0.88s / 1.18s</b> (10 / 1000 frames)</sub>
        <br><sub><b>Memory</b> 105M / 1.2G → <b>119M / 1.0G</b> RAM · 37–512 MiB VRAM</sub>
        <br><sub><b>Parity</b> GPU == CPU byte-identical</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-198-3033x.svg" alt="198-3033x"><br><sub>vs Python (32 thr) · v0.2.0: 2.52× (1t, −39× RSS) · 2.07× (8t, −26× RSS) vs v0.1.0</sub>
        <br><sub><b>Time</b> 5.14s / 425s → <b>0.026s / 0.140s</b></sub>
        <br><sub><b>Memory</b> 105M / 1.2G → <b>18M / 1.0G</b> RAM</sub>
        <br><sub><b>Parity</b> max_abs 3.2e-12 (TIP4P FP64)</sub>
      </td>
    </tr>
    <tr><th colspan="2" align="left"><a name="sequence-alignment-and-trees"></a>Sequence alignment and trees</th></tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/mafft-fast/README.md">mafft-fast</a></b><br><sub>MAFFT v7.526<br>Kazutaka Katoh, Daron M. Standley et al. (MAFFT); Lucas Goiriz (<code>luksgrin</code>, rust-MAFFT)<br><a href="https://mafft.cbrc.jp/alignment/software/">MAFFT</a> · <a href="https://github.com/luksgrin/rust-MAFFT">rust-MAFFT</a> · <a href="https://doi.org/10.1093/molbev/mst010">Paper</a> · BSD-3 &amp; MIT</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-77-189x.svg" alt="77-189x"><br><sub>DP · 4.6× e2e</sub>
        <br><sub><b>Time</b> 7.88s → <b>0.044s</b> (L-INS-i DP)</sub>
        <br><sub><b>Memory</b> 0 → <b>0.51G</b> VRAM (518M)</sub>
        <br><sub><b>Parity</b> 25/25 bit-exact</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-2-8-5-3x.svg" alt="2.8-5.3x"><br><sub>vs C MAFFT (16 thr)</sub>
        <br><sub><b>Time</b> 2.70s → <b>0.66s</b> (adeno L)</sub>
        <br><sub><b>Memory</b> 287M → <b>2.0M</b> (FFT-NS-2)</sub>
        <br><sub><b>Parity</b> 25/25 bit-exact</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/muscle-fast/README.md">muscle-fast</a></b><br><sub>MUSCLE v5.3<br>Robert C. Edgar<br><a href="https://github.com/rcedgar/muscle">Code</a> · <a href="https://doi.org/10.1038/s41467-022-34630-w">Paper</a> · GPL-3.0</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-150-763x.svg" alt="150-763x"><br><sub>1 thr · 17–88× (16 thr)</sub>
        <br><sub><b>Time</b> 61.8s → <b>0.70s</b> (hemo 500)</sub>
        <br><sub><b>Memory</b> 866M → <b>380M</b> + 0.52G VRAM</sub>
        <br><sub><b>Parity</b> 100% exact (5/7 MD5)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-3-5-5-9x.svg" alt="3.5-5.9x"><br><sub>vs MUSCLE 5.3 · v0.2.0 +67% <code>50x450</code> / −69–87% RSS</sub>
        <br><sub><b>Time</b> 1.57s → <b>0.94s</b> (50×450, 16t) · 0.81s → <b>0.69s</b></sub>
        <br><sub><b>Memory</b> 507M → <b>67M</b> (−87%) · 887M → <b>192M</b> (−78%, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% SHA-256 exact (1t=16t=v0.1.0)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/famsa-fast/README.md">famsa-fast</a></b><br><sub>FAMSA 2 v2.5.2 (v0.4.0)<br>Adam Gudyś, Andrzej Zieleziński, Cedric Notredame, Agnieszka Debudaj-Grabysz &amp; Sebastian Deorowicz (REFRESH)<br><a href="https://github.com/refresh-bio/FAMSA">Code</a> · <a href="https://doi.org/10.1038/s41587-026-03095-3">FAMSA 2</a> · <a href="https://www.nature.com/articles/srep33964">FAMSA</a> · GPL-3.0</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-6-89x-e2e.svg" alt="6.89x e2e"><br><sub>42–348× tree</sub>
        <br><sub><b>Time</b> 22.7s → <b>3.29s</b> (100k LRR)</sub>
        <br><sub><b>Memory</b> 0 → <b>0.34G</b> VRAM (O(N))</sub>
        <br><sub><b>Parity</b> 16/16 bit-exact</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-2-4-4-6x.svg" alt="2.4-4.6x"><br><sub>e2e (32 thr)</sub>
        <br><sub><b>Time</b> 22.7s → <b>9.54s</b> (100k) · 4.23→<b>2.06s</b> (2k×500)</sub>
        <br><sub><b>Memory</b> <b>37M</b> vs 372M (−9.9×, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% bit-exact (1t=16t)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/clustalo-fast/README.md">clustalo-fast</a></b><br><sub>Clustal Omega v1.2.4 (v0.2.0)<br>Fabian Sievers, Andreas Wilm, David Dineen, Toby J. Gibson, Kevin Karplus, Weizhong Li, Rodrigo Lopez, Hamish McWilliam, Michael Remmert, Johannes Söding, Julie D. Thompson &amp; Desmond G. Higgins<br><a href="http://www.clustal.org/omega/">Code</a> · <a href="https://doi.org/10.1038/msb.2011.75">Paper</a> · GPL-2.0</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-4-6-15-2x.svg" alt="4.6-15.2x"><br><sub>matched 16t (RTX 3070 Ti)</sub>
        <br><sub><b>Time</b> 85.3s → <b>5.60s</b> (long1000) · 11.4s → <b>1.56s</b> (hemo4188)</sub>
        <br><sub><b>Memory</b> <b>9–20M</b> VRAM</sub>
        <br><sub><b>Parity</b> CU13 == CU12 == CPU == upstream MD5</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-10-2-28-3x.svg" alt="10.2-28.3x"><br><sub>matched 16t · +1.73–2.01× vs v0.1 (EPYC AVX2)</sub>
        <br><sub><b>Time</b> 439.5s → <b>15.5s</b> (long5000) · 23.1→<b>11.5s</b> (1t)</sub>
        <br><sub><b>Memory</b> 350M → <b>302M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% bit-exact vs v0.1 &amp; upstream (1t=16t)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><b><a href="tools/clustalw-fast/README.md">clustalw-fast</a></b><br><sub>ClustalW 2.1<br>Mark A. Larkin, Gordon Blackshields, Nigel P. Brown, R. Chenna, Paul A. McGettigan, Hamish McWilliam, Franck Valentin, Iain M. Wallace, Andreas Wilm, Rodrigo Lopez, Julie D. Thompson, Toby J. Gibson, and Desmond G. Higgins<br><a href="http://www.clustal.org/clustal2/">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btm404">Paper</a> · <a href="https://www.gnu.org/licenses/lgpl-3.0.en.html">LGPL-3.0</a></sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-15-6-68-3x.svg" alt="15.6-68.3x"><br><sub>68.3× 300×300 · 60.6× 200×300 · 32× DNA/prot (16t; 4–5.5× 1t) · v0.2.0: 3.18× 50×200 · 1.39× UPGMA · 1.29× DNA (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 56.6s → <b>0.83s</b> (300×300) · 24.6s → <b>0.41s</b> (200×300)</sub>
        <br><sub><b>Memory</b> 4M → <b>6–9M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> 20/20 + 7/7 100% byte-identical (<code>.aln</code> &amp; <code>.dnd</code>, 1t=16t)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/emboss-align-fast/README.md">emboss-align-fast</a></b><br><sub>EMBOSS 6.6.0.0<br>Peter Rice, Ian Longden &amp; Alan Bleasby<br><a href="https://emboss.sourceforge.net/">Code</a> · <a href="https://doi.org/10.1016/S0168-9525(00)02024-2">Paper</a> · GPL-2.0 / LGPL-2.0</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-37-157x.svg" alt="37-157x"><br><sub>needle/water vs EMBOSS 6.6 (RTX A5000)</sub>
        <br><sub><b>Time</b> 121.1s → <b>0.77s</b> (water 1 × 27,546)</sub>
        <br><sub><b>Memory</b> 19M → <b>203M</b> RAM + 4.0G VRAM</sub>
        <br><sub><b>Parity</b> Byte-identical reports</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-15-300x.svg" alt="15-300x"><br><sub>1 thr 15-36x · 16 thr 52-300x · v0.2.0: 1.33× water / 1.23× needle (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 129.2s → <b>0.43s</b> (water 1 × 27,546, 16 thr)</sub>
        <br><sub><b>Memory</b> 19M → <b>158M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> Byte-identical reports</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/fasttree-fast/README.md">fasttree-fast</a></b><br><sub>FastTree v2.1.8<br>Morgan N. Price, Paramvir S. Dehal &amp; Adam P. Arkin (LBNL)<br><a href="http://www.microbesonline.org/fasttree/">Code</a> · <a href="https://doi.org/10.1371/journal.pone.0009490">Paper</a> · GPL-2.0-or-later</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-3-16x.svg" alt="3.16x"><br><sub>vs FastTreeMP-16 (RTX A5000)</sub>
        <br><sub><b>Time</b> 23.9 min → <b>7.6 min</b> (14.6k × 860, 16 thr)</sub>
        <br><sub><b>Memory</b> 622M → <b>762M</b> RAM + 286M VRAM</sub>
        <br><sub><b>Parity</b> Identical tree</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-1-7-4-1x.svg" alt="1.7-4.1x"><br><sub>v0.3.0: 1.56× JC 16t · 1.32× GTR+G 16t · 1.23× LG 16t (−49% spin) vs v0.2.0</sub>
        <br><sub><b>Time</b> 41.2s → <b>10.2s</b> (380 × 1887, 16 thr)</sub>
        <br><sub><b>Memory</b> 75M → <b>81M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> Identical tree</sub>
      </td>
    </tr>
    <tr><th colspan="2" align="left"><a name="profiles-and-coevolution"></a>Profiles and coevolution</th></tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/hhsuite-fast/README.md">hhsuite-fast</a></b><br><sub>HH-suite 3.3.0 (v0.3.0)<br>Martin Steinegger, Markus Meier, Milot Mirdita, Harald Vöhringer, Stephan J. Haunsberger &amp; Johannes Söding<br><a href="https://github.com/soedinglab/hh-suite">Code</a> · <a href="https://doi.org/10.1186/s12859-019-3019-7">Paper</a> · GPL-3.0</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-2-5-6-4x.svg" alt="2.5-6.4x"><br><sub>10.8× <code>hhblits -n 2</code> · 7.79× <code>hhsearch</code> (16t, v0.3.0: 1.57× / 1.33× 1t vs v0.2.0)</sub>
        <br><sub><b>Time</b> 2.31s → <b>0.30s</b> (<code>hhsearch</code> 16t) · 4.36s → <b>0.41s</b> (<code>hhblits</code> 16t)</sub>
        <br><sub><b>Memory</b> 673M → <b>66M</b> (−10×, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% byte-exact <code>.hhr</code> + <code>-oa3m</code></sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-2-4-4-1x.svg" alt="2.4-4.1x"><br><sub>4.1× RTX 5090 <code>hhblits</code> · 2.4–3.3× A5000 6k DB (<code>--device cuda</code>)</sub>
        <br><sub><b>Time</b> 26.9s → <b>11.2s</b> (6k <code>hhsearch</code>) · 33.4s → <b>10.1s</b></sub>
        <br><sub><b>Memory</b> 1127M → <b>264M</b> + <b>0.21–0.65G</b> VRAM</sub>
        <br><sub><b>Parity</b> CPU=CU13=CU12=stock 3.3.0 exact</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/hmmer-fast/README.md">hmmer-fast</a></b><br><sub>HMMER 3.4<br>Sean R. Eddy and the HMMER development team (Eddy/Rivas Lab, Harvard)<br><a href="https://github.com/EddyRivasLab/hmmer">Code</a> · <a href="https://doi.org/10.1371/journal.pcbi.1002195">Paper</a> · BSD-3-Clause · <a href="http://hmmer.org">HMMER</a></sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-23-8-143x.svg" alt="23.8-143x"><br><sub>hmmsearch 23.8–39× · hmmscan 88–143× (L40 / A5000, 16 thr)</sub>
        <br><sub><b>Time</b> 1272s → <b>31.1s</b> L40 / <b>53.4s</b> A5000 · 720s → <b>4.3–8.2s</b> scan</sub>
        <br><sub><b>Memory</b> 1159M → <b>748M</b> RAM + 0.25–0.90G VRAM</sub>
        <br><sub><b>Parity</b> CUDA 13 == CUDA 12 == CPU exact (34/34 verified)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-25-7-162x.svg" alt="25.7-162x"><br><sub>hmmsearch 25.7× · hmmscan 162× (EPYC AVX2, 16 thr)</sub>
        <br><sub><b>Time</b> 1215s → <b>47.3s</b> search · 789s → <b>4.87s</b> scan (16 thr)</sub>
        <br><sub><b>Memory</b> 978M → <b>380M</b> search · <b>120M</b> scan (0 VRAM)</sub>
        <br><sub><b>Parity</b> 15/15 files identical · 0 diff lines full-size</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/jackhmmer-fast/README.md">jackhmmer-fast</a></b><br><sub>HMMER 3.4 (<code>phmmer</code>/<code>jackhmmer</code>)<br>Sean R. Eddy &amp; HMMER development team (Eddy/Rivas Lab, Harvard)<br><a href="https://github.com/EddyRivasLab/hmmer">Code</a> · <a href="https://doi.org/10.1371/journal.pcbi.1002195">Paper</a> · BSD-3-Clause · <a href="http://hmmer.org">HMMER</a></sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-4-7-6-9x.svg" alt="4.7-6.9x"><br><sub>6.85× <code>phmmer</code> (5.26–5.63× 16t) · 4.66–5.78× <code>jackhmmer -N 3</code> (575k Swiss-Prot) · v0.2.0: 2.43× <code>phmmer</code> 575k / 1.90× <code>-N 3</code> (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 23.2s → <b>3.39–4.12s</b> (<code>phmmer</code>) · 82.3s → <b>14.2s</b> (<code>-N 3</code>)</sub>
        <br><sub><b>Memory</b> 186–405M → <b>387–509M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> 31,307/31,307 exact <code>phmmer</code> · 98.95% <code>-N 3</code></sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-3-4-9-1x.svg" alt="3.4-9.1x"><br><sub>9.09× <code>phmmer</code> L40 vs same-node stock (3.95× vs CPU) · L4/A5000 verified</sub>
        <br><sub><b>Time</b> 59.1s → <b>6.50s</b> (L40 <code>phmmer</code>) · <b>25.9s</b> (<code>-N 3</code>)</sub>
        <br><sub><b>Memory</b> <b>0.35–0.74G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> CPU=CU13=CU12 exact (14/14 configs)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/phmmer-fast/README.md">phmmer-fast</a></b><br><sub>HMMER 3.4 (<code>phmmer</code> / <code>nhmmscan</code> / <code>hmmfetch</code> / <code>hmmstat</code> / <code>makehmmerdb</code>)<br>Sean R. Eddy (HHMI / Harvard)<br><a href="http://hmmer.org/">Code</a> · <a href="https://doi.org/10.1371/journal.pcbi.1002195">Paper</a> · BSD-3-Clause / Clean-room MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-4-0-46-7x.svg" alt="4.0-46.7x"><br><sub>46.7× <code>phmmer</code> (16t, <code>null2</code>) · 17.4× 1t · 4.0× <code>nhmmscan</code> · v0.3.0</sub>
        <br><sub><b>Time</b> 11.20s → <b>0.24s</b> (<code>phmmer</code>) · 0.20s → <b>0.05s</b></sub>
        <br><sub><b>Memory</b> 28.7M → <b>6.0M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> FP -99.3% (19 vs 29 stk) · r=0.99970 · rec=100%</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-0-1-0-3x.svg" alt="0.1-0.3x"><br><sub>0.34× <code>phmmer</code> · 0.07× <code>nhmmscan</code> vs 1t (init bound, CPU default)</sub>
        <br><sub><b>Time</b> 0.35s → <b>1.03s</b> (A5000)</sub>
        <br><sub><b>Memory</b> CUDA 13/12 (<code>--device gpu</code>)</sub>
        <br><sub><b>Parity</b> 100% SHA-256==CPU</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/hmmbuild-fast/README.md">hmmbuild-fast</a></b><br><sub>HMMER 3.4 (<code>hmmbuild</code> / <code>hmmalign</code> / <code>hmmemit</code>)<br>Sean R. Eddy (HHMI / Harvard)<br><a href="http://hmmer.org/">Code</a> · <a href="https://doi.org/10.1371/journal.pcbi.1002195">Paper</a> · BSD-3-Clause / Clean-room MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-5-2-29-9x.svg" alt="5.2-29.9x"><br><sub>29.9× <code>hmmalign</code> 16t (5.17× 1t) · 11.4× build · 8.17× <code>multi_50</code></sub>
        <br><sub><b>Time</b> 2.38s → <b>0.08s</b> (16t) · <b>0.46s</b> (1t)</sub>
        <br><sub><b>Memory</b> 8M → <b>3M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> <code>hmmsearch</code> r=0.999487 (199/199, 20/20)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-0-4-4-7x.svg" alt="0.4-4.7x"><br><sub>4.7× <code>multi_50</code> vs 1t (A5000, ctx-init bound)</sub>
        <br><sub><b>Time</b> 4.46s → <b>0.94s</b> (A5000)</sub>
        <br><sub><b>Memory</b> CUDA 13/12 (<code>--device gpu</code>)</sub>
        <br><sub><b>Parity</b> 100% SHA-256==CPU</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/nhmmer-fast/README.md">nhmmer-fast</a></b><br><sub>HMMER 3.4 (<code>nhmmer</code>/<code>hmmbuild</code>/<code>hmmalign</code>)<br>Travis J. Wheeler, Sean R. Eddy &amp; HMMER development team (Eddy/Rivas Lab, Harvard)<br><a href="https://github.com/EddyRivasLab/hmmer">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btt403">Paper</a> · BSD-3-Clause · <a href="http://hmmer.org">HMMER</a></sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-3-3-10-6x.svg" alt="3.3-10.6x"><br><sub>10.55× <code>hmmalign</code> DNA · 5.79× prot · 5.10× <code>hmmbuild</code> 1t · 3.33× <code>nhmmer</code> (16t) · v0.2.0: 1.21× 5-FASTA (16t) · 1.10× <code>hmmbuild</code> (8t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 1.16s → <b>0.11s</b> (<code>hmmalign</code>) · 6.19s → <b>1.86s</b> (<code>nhmmer</code>)</sub>
        <br><sub><b>Memory</b> 70–190M RAM (bidir <code>.hmm</code>, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% recall (r=0.9998) · 2,000/2,000 exact cols</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-5-5-15-6x.svg" alt="5.5-15.6x"><br><sub>15.55× <code>nhmmer</code> L40 vs 1t stock (4.4–6.0× vs same-node CPU on L40/L4/A5000)</sub>
        <br><sub><b>Time</b> 60.4s → <b>3.88s</b> (40 HMM × 37.9 Mbp L40)</sub>
        <br><sub><b>Memory</b> <b>0.34G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> CPU=CU13=CU12 exact (exact minus strand)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/plmc-cuda/README.md">plmc-cuda</a></b><br><sub>PLMC <code>1a9a1e9</code><br>T. Hopf, J. Ingraham, F. Poelwijk, C. Schärfe, M. Springer, C. Sander &amp; D. Marks (Marks Lab)<br><a href="https://github.com/debbiemarkslab/plmc">Code</a> · <a href="https://www.nature.com/articles/nbt.3769">Paper</a> · MIT</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-321-491x.svg" alt="321-491x"><br><sub>1 thr · 67–102× (16 thr)</sub>
        <br><sub><b>Time</b> 178s / 37.1s → <b>0.55s</b> (FP64)</sub>
        <br><sub><b>Memory</b> 0 → <b>0.5–2.0G</b> VRAM</sub>
        <br><sub><b>Parity</b> 159/159, byte-exact</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-29-49x.svg" alt="29-49x"><br><sub>1 thr · 6.1–10.3× (16 thr) · v0.2.0: 1.14× FP64 (1t) · 1.09× (8t) · 1.08× (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 178s / 37.1s → <b>6.08s</b> (64 thr)</sub>
        <br><sub><b>Memory</b> n/r → <b>0.25–2G</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> 159/159, exact FP64</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/gemme-fast/README.md">gemme-fast</a></b><br><sub>GEMME (2019)<br>Elodie Laine, Yasaman Karami &amp; Alessandra Carbone (LCQB, Sorbonne Univ.)<br><a href="http://www.lcqb.upmc.fr/GEMME/">Code</a> · <a href="https://doi.org/10.1093/molbev/msz179">Paper</a> · MIT</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-15-8-127x-gpu.svg" alt="15.8-127x GPU"><br><sub>vs R · CUDA init bound</sub>
        <br><sub><b>Time</b> 10.7s / 91.6s → <b>0.68s / 0.72s</b> (14.8k / 236k seq)</sub>
        <br><sub><b>Memory</b> 373M / 3.8G → <b>107M / 164M</b> RAM · 8–121 MiB VRAM</sub>
        <br><sub><b>Parity</b> GPU == CPU byte-identical</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-370-405x.svg" alt="370-405x"><br><sub>vs R (32 thr) · v0.2.0: 2.11× 236k (16t; stats 4.29×) · 1.52× 14.8k (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 10.7s / 91.6s → <b>0.029s / 0.226s</b></sub>
        <br><sub><b>Memory</b> 373M / 3.8G → <b>5.5M / 63M</b> RAM</sub>
        <br><sub><b>Parity</b> max_abs 5.0e-14 vs R (FP64)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/ccmpred-fast/README.md">ccmpred-fast</a></b><br><sub>CCMpred (v0.2.0)<br>Stefan Seemayer, Markus Gruber &amp; Johannes Söding<br><a href="https://github.com/soedinglab/CCMpred">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btu500">Paper</a> · AGPL-3.0 / Clean-room MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-13-9-19-2x.svg" alt="13.9-19.2x"><br><sub>19.2× <code>1atzA</code> · 17.4× <code>1b70</code> · +1.36× 150×1500 / +1.23× 200×2000 (v0.2)</sub>
        <br><sub><b>Time</b> 40.4s → <b>2.32s</b> (<code>1b70</code>) · 9.22s → <b>0.48s</b> (<code>1atzA</code>)</sub>
        <br><sub><b>Memory</b> 1.1G → <b>908M</b> RAM (0 VRAM, zero <code>libncurses5</code>)</sub>
        <br><sub><b>Parity</b> r=0.996–0.99995 · L/5=100% (<code>1atzA</code>/<code>dhfr</code>)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-21-0-30-3x.svg" alt="21.0-30.3x"><br><sub>30.3× vs CPU · <b>2.2–3.4× vs stock GPU</b> (A5000/L40/A40)</sub>
        <br><sub><b>Time</b> 36.7s CPU / 2.63s GPU → <b>1.21s</b> (A5000) · 6.28s → <b>1.87s</b> (L40)</sub>
        <br><sub><b>Memory</b> <b>0.07–0.86G</b> VRAM (<code>-d 0</code> / <code>--device gpu</code>)</sub>
        <br><sub><b>Parity</b> GPU vs CPU r=1.000000 · A5000=L40=A40 exact</sub>
      </td>
    </tr>
    <tr><th colspan="2" align="left"><a name="nucleotide-search-and-blast-databases"></a>Nucleotide search and BLAST databases</th></tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/tblastn-fast/README.md">tblastn-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>tblastn</code>/<code>blastx</code>)<br>Stephen F. Altschul, Christiam Camacho, Thomas L. Madden, Alejandro A. Schäffer, Yi-Kuo Yu et al. (NCBI)<br><a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1186/1471-2105-10-421">Paper</a> · Public Domain / MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-2-4-4-5x.svg" alt="2.4-4.5x"><br><sub>4.53× <code>tblastn</code> (500q × 37.9M) · 3.70× <code>blastx</code> 50k · 2.41× 575k (16t, default CPU) · v0.2.0: <code>blastx</code> 8t s3 1.49× / tot 1.06× vs v0.1.0</sub>
        <br><sub><b>Time</b> 21.3s → <b>4.69s</b> (<code>tblastn</code>) · 27.8s → <b>7.53s</b> (<code>blastx</code>)</sub>
        <br><sub><b>Memory</b> 0.20G → <b>0.28G</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> 98.5–99.6% recall · r=0.996–0.998 · 100% frame</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-4-2-7-0x.svg" alt="4.2-7.0x"><br><sub>7.0× <code>blastx</code> 575k E2E (27–33× S1+2) · 4.2× <code>tblastn</code> 500q (L40/L4/A5000)</sub>
        <br><sub><b>Time</b> 210.3s → <b>30.0s</b> (575k L40) · 21.3s → <b>5.04s</b> (L4)</sub>
        <br><sub><b>Memory</b> <b>0.72–1.09G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> CPU=CU13=CU12 exact (13/13 configs)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/tblastx-fast/README.md">tblastx-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>tblastx</code> 6-frame vs 6-frame)<br>Stephen F. Altschul, Christiam Camacho, Thomas L. Madden, Alejandro A. Schäffer et al. (NCBI)<br><a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1186/1471-2105-10-421">Paper</a> · Public Domain / MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-2-5-3-3x.svg" alt="2.5-3.3x"><br><sub>3.32× <code>q50×s2000</code> · 2.85× <code>-seg no</code> · 2.46× 38Mb genome (16t, default CPU) · v0.2.0: 1.12× <code>s2000</code> (1t) · 1.10× <code>s4000</code> (8t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 1.03s → <b>0.31s</b> (<code>s2000</code>) · 10.45s → <b>4.24s</b> (38Mb)</sub>
        <br><sub><b>Memory</b> 17.4M → <b>5.1M</b> RAM (−3.4×, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 100.00% pair rec (r=0.9994–1.0) · v4/v5 DB</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-5-4-9-4x.svg" alt="5.4-9.4x"><br><sub>9.37× L40 · 8.48× A5000 vs 1t (<b>1.88× vs 16t</b> on 38Mb genome)</sub>
        <br><sub><b>Time</b> 21.46s 1t / 4.31s 16t → <b>2.29s</b> (L40) · <b>2.53s</b> (A5000)</sub>
        <br><sub><b>Memory</b> <b>0.23–0.45G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> 12-way CPU=L40=A5000 CU13=CU12 exact</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/blastn-fast/README.md">blastn-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>blastn</code>/<code>megablast</code>)<br>Stephen F. Altschul, Zheng Zhang, Aleksandr Morgulis, Christiam Camacho, Thomas L. Madden et al. (NCBI)<br><a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1089/10665270050081478">Paper</a> · Public Domain / MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-2-1-6-2x.svg" alt="2.1-6.2x"><br><sub>6.16× <code>blastn-short</code> · 4.35× <code>blastn</code> · 3.89× <code>megablast</code> · 2.09× <code>dc-megablast</code> (16t) · v0.2.0: 2.06× <code>megablast</code> · 1.71× <code>dc-megablast</code> · 1.47× short (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 11.2s → <b>1.81s</b> (short) · 5.22s → <b>1.20s</b> (<code>blastn</code>)</sub>
        <br><sub><b>Memory</b> 40M → <b>30M</b> (short) · 180M <code>blastn</code> (0 VRAM)</sub>
        <br><sub><b>Parity</b> 99.92–100% recall · r=0.999+ · 100% strand</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-6-6-21-4x.svg" alt="6.6-21.4x"><br><sub>21.4× <code>blastn-short</code> E2E (L4; 31–63× S1+2 across all 4 tasks)</sub>
        <br><sub><b>Time</b> 11.2s → <b>0.52s</b> (L4 short) · 0.02–0.22s S1+2</sub>
        <br><sub><b>Memory</b> <b>0.24–0.54G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> CPU=CU13=CU12 exact (all 4 tasks)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/makeblastdb-fast/README.md">makeblastdb-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>makeblastdb</code> &amp; <code>blastdbcmd</code>)<br>Christiam Camacho, George Coulouris, Vahram Avagyan, Ning Ma, Jason Papadopoulos, Kevin Bealer &amp; Thomas L. Madden (NCBI)<br><a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1186/1471-2105-10-421">Paper</a> · Public Domain / MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-11-3-31-4x.svg" alt="11.3-31.4x"><br><sub>31.4× <code>blastdbcmd</code> 200k · 24.2× <code>-entry all</code> · 17.5× <code>makeblastdb</code> 575k (16t) · v0.2.0: 1.57× default (1t) · 1.23× <code>-parse_seqids</code> / 200k (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 11.04s → <b>0.63s</b> (575k) · 5.34s → <b>0.17s</b> (200k)</sub>
        <br><sub><b>Memory</b> 0 VRAM (AVX-512 / AVX2)</sub>
        <br><sub><b>Parity</b> 100.00% BIT-EXACT <code>.phr/.psq</code>/ISAM · stock <code>blastp/n</code> <code>diff=0</code></sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-8-3-10-9x.svg" alt="8.3-10.9x"><br><sub>10.9× A5000 / 8.5× L40 575k · 9.7× <code>-parse_seqids</code> · 8.3× <code>blastdbcmd</code></sub>
        <br><sub><b>Time</b> 11.04s → <b>1.01s</b> (A5000) · 9.93s → <b>1.20s</b> (A5000)</sub>
        <br><sub><b>Memory</b> <b>0.67–0.89G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> 100.00% BIT-EXACT CPU=L40=A5000 CU13=CU12</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/blastmask-fast/README.md">blastmask-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>segmasker</code> &amp; <code>dustmasker</code>)<br>John C. Wootton, Scott Federhen, Aleksandr Morgulis, E. Michael Gertz, Alejandro A. Schäffer &amp; Richa Agarwala (NCBI)<br><a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1016/0097-8485(93)85006-X">SEG</a> · <a href="https://doi.org/10.1089/cmb.2006.13.1028">SDUST</a> · Public Domain / MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-26-0-50-8x.svg" alt="26.0-50.8x"><br><sub>36.7× <code>segmasker</code> 575k SwissProt (50.8× <code>-w 15</code>) · 26.0× <code>dustmasker</code> 111M (16t) · v0.2.0: 4.65× chr dust (16t) · 1.94× dust FA (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 55.35s → <b>1.51s</b> (575k) · 16.64s → <b>0.64s</b> (111M)</sub>
        <br><sub><b>Memory</b> Pure CPU (0 VRAM)</sub>
        <br><sub><b>Parity</b> 100.00% BYTE-EXACT (<code>diff=0</code>) vs BLAST+ 2.9.0</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-16-6-30-2x.svg" alt="16.6-30.2x"><br><sub>30.2× A5000 <code>segmasker</code> 575k · 18.0× L40 / 16.6× A5000 <code>dustmasker</code> 111M</sub>
        <br><sub><b>Time</b> 55.35s → <b>1.83s</b> (A5000) · 16.64s → <b>1.00s</b> (A5000)</sub>
        <br><sub><b>Memory</b> <b>0.44–1.31G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> 100.00% BYTE-EXACT Stock=CPU=CU13=CU12</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/windowmasker-fast/README.md">windowmasker-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>windowmasker</code>)<br>Aleksandr Morgulis, E. Michael Gertz, Alejandro A. Schäffer &amp; Richa Agarwala (NCBI)<br><a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/bti774">Paper</a> · Public Domain / MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-34-1-74-8x.svg" alt="34.1-74.8x"><br><sub>74.8× Pass 2 · 52.4× Pass 1 · 49.6× <code>-dust</code> (111M, 16t, default CPU) · v0.2.0: 1.52× L=10 (−61% RSS) · 1.28× L=12 (−22% RSS) vs v0.1.0</sub>
        <br><sub><b>Time</b> 41.90s → <b>0.56s</b> (Pass 2) · 41.89s → <b>0.80s</b> (Pass 1)</sub>
        <br><sub><b>Memory</b> 0 VRAM (AVX-512 / AVX2)</sub>
        <br><sub><b>Parity</b> 100.00% BYTE-EXACT (<code>diff=0</code>) · 5 genomes + bidir</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-35-8-54-4x.svg" alt="35.8-54.4x"><br><sub>54.4× A5000 Pass 1 (beats 16t CPU!) · 39.1× L40 Pass 1 · 36.1× L40 Pass 2</sub>
        <br><sub><b>Time</b> 41.89s → <b>0.77s</b> (A5000) · 41.90s → <b>1.16s</b> (L40)</sub>
        <br><sub><b>Memory</b> <b>0.58G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> 100.00% BYTE-EXACT Stock=CPU=CU13=CU12</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/blastfmt-fast/README.md">blastfmt-fast</a></b><br><sub>NCBI BLAST+ 2.9.0 (<code>convert2blastmask</code> &amp; <code>blast_formatter</code>)<br>Christiam Camacho, Thomas L. Madden et al. (NCBI)<br><a href="https://blast.ncbi.nlm.nih.gov/">Code</a> · <a href="https://doi.org/10.1186/1471-2105-10-421">Paper</a> · Public Domain / MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-15-5-53-7x.svg" alt="15.5-53.7x"><br><sub>53.7× <code>sp100k</code> ASN.1 · 30.0× DNA 50M · 16.0× <code>blast_formatter</code> (v0.2.0)</sub>
        <br><sub><b>Time</b> 1.61s → <b>0.03s</b> (<code>sp100k</code>) · 0.32s → <b>0.02s</b> (<code>bf</code>)</sub>
        <br><sub><b>Memory</b> 176M → <b>84M</b> XML (−2.1×, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% BYTE-EXACT (fixed <code>0xA7</code> BER tag)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-0-3-0-6x-init-bound.svg" alt="0.3-0.6x init-bound"><br><sub>bit-exact opt-in (CUDA init bound on 0.13s 111M)</sub>
        <br><sub><b>Time</b> 1.41s → <b>2.19s</b> (A5000)</sub>
        <br><sub><b>Memory</b> CUDA 13/12 (CPU default faster)</sub>
        <br><sub><b>Parity</b> 100% SHA-256 CPU=L40=A5000 CU13=CU12</sub>
      </td>
    </tr>
    <tr><th colspan="2" align="left"><a name="metagenomics-and-gene-prediction"></a>Metagenomics and gene prediction</th></tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/prodigal-fast/README.md">prodigal-fast</a></b><br><sub>Prodigal v2.6.3 (v0.3.0)<br>Doug Hyatt, Gwo-Liang Chen, Philip F. LoCascio, Miriam L. Land, Frank W. Larimer &amp; Loren J. Hauser (ORNL / UT)<br><a href="https://github.com/hyattpd/Prodigal">Code</a> · <a href="https://doi.org/10.1186/1471-2105-11-119">Paper</a> · GPL-3.0</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-146-302x.svg" alt="146-302x"><br><sub>meta mode vs Prodigal 2.6.3 (RTX A5000)</sub>
        <br><sub><b>Time</b> 5853s → <b>19.4s</b> (679 Mbp, 16 thr)</sub>
        <br><sub><b>Memory</b> 65M → <b>4.6G</b> RAM + 2.2G VRAM</sub>
        <br><sub><b>Parity</b> md5 = upstream</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-6-701x.svg" alt="6-701x"><br><sub>meta 399× (16t) · v0.3.0: 1.75× single 1t (−27% RSS) / 1.18× meta vs v0.2.0</sub>
        <br><sub><b>Time</b> 4847s → <b>6.91s</b> (679 Mbp meta, 64 thr)</sub>
        <br><sub><b>Memory</b> 58M → <b>1.9G</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> Identical gbk/faa/fna</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><b><a href="tools/kaiju-fast/README.md">kaiju-fast</a></b><br><sub>Kaiju (8 tools, v0.3.0)<br>Peter Menzel, Kim Lee Ng &amp; Anders Krogh (Univ. of Copenhagen)<br><a href="https://github.com/bioinformatics-centre/kaiju">Code</a> · <a href="https://doi.org/10.1038/ncomms11257">Paper</a> · GPL-3.0</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-6-2-24-9x.svg" alt="6.2-24.9x"><br><sub>v0.3.0: 1.37× PE <code>.gz</code> 16t · 1.28× SE Greedy 1t · −48–54% RSS vs v0.2.0</sub>
        <br><sub><b>Time</b> 4.39s → <b>0.63s</b> (PE Greedy, 16t) · 3.02s → <b>0.38s</b> (report)</sub>
        <br><sub><b>Memory</b> 412M → <b>17.2M</b> (−24× report, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% byte-exact (23/23 verified · bidir <code>.fmi</code>)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/kraken2-fast/README.md">kraken2-fast</a></b><br><sub>Kraken 2 v2.0.9-beta (v0.3.0)<br>Derrick E. Wood, Jennifer Lu &amp; Ben Langmead<br><a href="https://github.com/DerrickWood/kraken2">Code</a> · <a href="https://doi.org/10.1186/s13059-019-1891-0">Paper</a> · MIT</sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-3-7-8-8x.svg" alt="3.7-8.8x"><br><sub>vs Kraken 2 wall (RTX A5000)</sub>
        <br><sub><b>Time</b> 35.25s → <b>4.12s</b> (16M reads, 4 thr)</sub>
        <br><sub><b>Memory</b> 8.13G → <b>1.30G</b> RAM + 8.3G VRAM</sub>
        <br><sub><b>Parity</b> Byte-identical output</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-3-9-11-1x.svg" alt="3.9-11.1x"><br><sub>vs Kraken 2 wall · v0.3.0: 1.52× SE 1t / 1.36× PE 8t / 1.33× PE 16t (−16% RSS) vs v0.2.0</sub>
        <br><sub><b>Time</b> 6.89s → <b>0.62s</b> (4M reads, 32 thr)</sub>
        <br><sub><b>Memory</b> 8.70G → <b>8.20G</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> Byte-identical output</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/metabat2-fast/README.md">metabat2-fast</a></b><br><sub>MetaBAT 2 v2.11.2 (metagenomic contig binning)<br>Dongwan D. Kang, Feng Li, Edward Kirton, Ashleigh Thomas, Rob Egan, Hong An &amp; Zhong Wang (DOE JGI)<br><a href="https://bitbucket.org/berkeleylab/metabat">Code</a> · <a href="https://doi.org/10.7717/peerj.7359">Paper</a> · Modified BSD / Clean-room MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-43-0-65-8x.svg" alt="43.0-65.8x"><br><sub>43.7× 25k contigs (16t) · 43.0× 10k (16t) · 65.8× (1t, default CPU) · v0.2.0: 1.61× gz / 1.60× TNF (8t) · 1.40× (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 130.5s → <b>2.83s</b> (25k 16t) · 32.9s → <b>0.77s</b> (10k 16t)</sub>
        <br><sub><b>Memory</b> 589 KB bin (0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% purity &amp; completeness (ARI=1.000)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-56-2-63-4x.svg" alt="56.2-63.4x"><br><sub>63.4× L40 · 58.0× A5000 (25k contigs / 626M pairs; k-NN 0.49s)</sub>
        <br><sub><b>Time</b> 130.5s → <b>2.06s</b> (L40) · <b>2.25s</b> (A5000)</sub>
        <br><sub><b>Memory</b> <b>~0.11G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> 10-way CPU=CU13=CU12 byte-exact</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><b><a href="tools/mash-fast/README.md">mash-fast</a></b><br><sub>Mash v2.1 (v0.2.0)<br>Brian D. Ondov, Todd J. Treangen, Pall Melsted, Adam B. Mallonee, Nicholas H. Bergman, Sergey Koren, and Adam M. Phillippy<br><a href="https://github.com/marbl/Mash">Code</a> · <a href="https://doi.org/10.1186/s13059-016-0997-x">Paper</a> · <a href="https://github.com/marbl/Mash/blob/master/LICENSE.txt">BSD-3-Clause</a></sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-5-3-13-8x.svg" alt="5.3-13.8x"><br><sub>13.8× <code>dist</code> · 5.3–7.2× <code>sketch</code> · +1.07–1.19× vs v0.1</sub>
        <br><sub><b>Time</b> 3.33s → <b>0.24s</b> (1M <code>dist</code>, 16t) · 12.3s → <b>0.24s</b> (250M <code>sketch</code>)</sub>
        <br><sub><b>Memory</b> 24.5M → <b>6.0M</b> <code>screen</code> (0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% byte-exact · bidirectional <code>.msh</code> interop</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><b><a href="tools/fastani-fast/README.md">fastani-fast</a></b><br><sub>FastANI v1.33 (v0.2.0)<br>Chirag Jain, Luis M. Rodriguez-R, Adam M. Phillippy, Konstantinos T. Konstantinidis, and Srinivas Aluru<br><a href="https://github.com/ParBLiSS/FastANI">Code</a> · <a href="https://doi.org/10.1038/s41467-018-07641-9">Paper</a> · <a href="https://github.com/ParBLiSS/FastANI/blob/master/LICENSE">Apache-2.0</a></sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-7-5-81-3x.svg" alt="7.5-81.3x"><br><sub>12.5× 16×16 · +1.18–1.38× vs v0.1 (sketch 1.62×)</sub>
        <br><sub><b>Time</b> 7.40s → <b>0.59s</b> (16×16, 16t) · 48.0s → <b>6.44s</b> (1t)</sub>
        <br><sub><b>Memory</b> 548M → <b>247M</b> RAM (−55%, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 156/156 exact pairs (mean |ΔANI| 0.020%, 1t=16t)</sub>
      </td>
    </tr>
    <tr><th colspan="2" align="left"><a name="rna-structure-and-annotation"></a>RNA structure and annotation</th></tr>
    <tr>
      <td valign="top"><b><a href="tools/infernal-fast/README.md">infernal-fast</a></b><br><sub>Infernal 1.1.2<br>Eric P. Nawrocki &amp; Sean R. Eddy (Eddy/Rivas Lab)<br><a href="https://github.com/EddyRivasLab/infernal">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btt509">Paper</a> · BSD-3-Clause</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-1-3-10-0x.svg" alt="1.3-10.0x"><br><sub>6.83× <code>--rfam</code> · 6.00× <code>minifam</code> · 2.29× <code>cmscan</code> (16t, v0.3.0: 0.11→<b>0.06s</b> <code>--rfam</code>, −20–29% RSS vs v0.2.0)</sub>
        <br><sub><b>Time</b> 0.41s → <b>0.06s</b> (<code>--rfam</code>) · 0.72s → <b>0.12s</b> (<code>minifam</code>)</sub>
        <br><sub><b>Memory</b> 264M → <b>82M</b> RAM (−69%, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% sig · tRNA 39.9b <code>--rfam</code> OK · 1t=16t</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/viennarna-fast/README.md">viennarna-fast</a></b><br><sub>ViennaRNA 2.5.1 (v0.2.0)<br>Ronny Lorenz, Stephan H. Bernhart, Christian Höner zu Siederdissen, Hakim Tafer, Christoph Flamm, Peter F. Stadler &amp; Ivo L. Hofacker (Univ. of Vienna)<br><a href="https://github.com/ViennaRNA/ViennaRNA">Code</a> · <a href="https://doi.org/10.1186/1748-7188-6-26">Paper</a> · Clean-room MIT · <a href="https://www.tbi.univie.ac.at/RNA/">ViennaRNA</a></sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-4-0-61-5x.svg" alt="4.0-61.5x"><br><sub>61.5× MFE · 32.4× <code>-p</code> · +1.30× long MFE 16t (v0.2)</sub>
        <br><sub><b>Time</b> 24.0s → <b>0.39s</b> (500 MFE) · 6.21s → <b>1.51s</b> (2k, 16t)</sub>
        <br><sub><b>Memory</b> 10M → <b>65M</b> RAM (836 KB bin, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% 0.00 kcal/mol (2,000 MFE + 1,400 eval)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-4-3-40-6x.svg" alt="4.3-40.6x"><br><sub>40.6× vs 1t (500 MFE) · 4.34× vs 16t (2k, L40; verified on 5 GPU archs)</sub>
        <br><sub><b>Time</b> 24.0s → <b>0.59s</b> (L40) · 6.21s → <b>1.43s</b> (2k L40)</sub>
        <br><sub><b>Memory</b> <b>≤0.75G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> CPU=CU13=CU12 exact across 5 GPU archs</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/trnascan-fast/README.md">trnascan-fast</a></b><br><sub>tRNAscan-SE (v0.2.0)<br>Todd M. Lowe &amp; Sean R. Eddy<br><a href="http://lowelab.ucsc.edu/tRNAscan-SE/">Code</a> · <a href="https://doi.org/10.1093/nar/25.5.955">Paper</a> · GPL-2.0 / Clean-room MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-121-3-528-0x.svg" alt="121.3-528.0x"><br><sub>528.0× <i>E. coli</i> · +2.82× <code>-E</code> / +2.77× <code>-G</code> · −48% RSS (v0.2)</sub>
        <br><sub><b>Time</b> 26.4s → <b>0.05s</b> (<i>E. coli</i>) · 10.4s → <b>0.02s</b> (<i>Aquifex</i>)</sub>
        <br><sub><b>Memory</b> 9M → <b>5M</b> RAM (zero Perl, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 99.61% recall (100% non-Undet) · 61/61 introns · 0 bp med</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-18-5-24-1x.svg" alt="18.5-24.1x"><br><sub>24.1× L40 · 18.5× A5000 (94.1 Mbp metagenome; 21.9 ms Stage-1 GPU scan)</sub>
        <br><sub><b>Time</b> ~237s → <b>9.85s</b> (L40) · <b>12.8s</b> (A5000)</sub>
        <br><sub><b>Memory</b> 254–256M RSS (<code>--device gpu</code> CUDA 13/12)</sub>
        <br><sub><b>Parity</b> 100% byte-exact CPU=L40=A5000 CU13=CU12</sub>
      </td>
    </tr>
    <tr><th colspan="2" align="left"><a name="sequence-files-and-genome-analysis"></a>Sequence files and genome analysis</th></tr>
    <tr>
      <td valign="top"><b><a href="tools/seqkit-fast/README.md">seqkit-fast</a></b><br><sub>SeqKit v2.8.0 (16 tools, v0.3.0)<br>Wei Shen, Botond Sipos &amp; Liuyang Zhao<br><a href="https://github.com/shenwei356/seqkit">Code</a> · <a href="https://doi.org/10.1002/imt2.191">Paper</a> · MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-4-8-37-8x.svg" alt="4.8-37.8x"><br><sub>157× <code>translate</code> · 45.7× <code>rmdup</code> · 43.0× <code>grep</code> (v0.3.0: 2.90× <code>sort</code>, 2.67× <code>stats</code> 16t vs v0.2.0)</sub>
        <br><sub><b>Time</b> 15.8s → <b>0.42s</b> (<code>translate</code>) · 3.71s → <b>0.24s</b> (<code>grep -s</code>)</sub>
        <br><sub><b>Memory</b> 114M → <b>6.0M</b> (<code>grep -s</code>, −19×) · 50M → <b>6M</b> (1t, 0 VRAM)</sub>
        <br><sub><b>Parity</b> 100% byte-exact <code>cmp</code> (64/67 verified, 1t=16t)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><b><a href="tools/seqtk-fast/README.md">seqtk-fast</a></b><br><sub>seqtk 1.1 (v0.2.0)<br>Heng Li<br><a href="https://github.com/lh3/seqtk">Code</a> · <a href="https://github.com/lh3/seqtk/blob/master/LICENSE">MIT</a></sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-10-3-63-0x.svg" alt="10.3-63.0x"><br><sub>63× <code>comp</code> (+1.33× v0.2) · 17.7× <code>fqchk</code> · 15.3× <code>seq -r</code></sub>
        <br><sub><b>Time</b> 3.03s → <b>0.048s</b> (1M <code>comp</code>) · 0.78s → <b>0.051s</b> (<code>seq -r</code>)</sub>
        <br><sub><b>Memory</b> 2M → <b>5–34M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> 48/48 exact MD5 across all 17 subcommands (1t=16t)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><b><a href="tools/ufasta-fast/README.md">ufasta-fast</a></b><br><sub>ufasta 0.0.3 (14 cmds)<br>Guillaume Marçais (CMU / UMD)<br><a href="https://github.com/gmarcais/ufasta">Code</a> · GPL-3.0 / Clean-room MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-1-5-6-2x.svg" alt="1.5-6.2x"><br><sub>6.22× <code>rc</code> · 5.41× <code>n50 -a</code> (16t) · 2.06× <code>sort</code> · 1.67× <code>hsort</code> · v0.2.0: 5.59× <code>format</code> · 3.11× <code>sizes</code> · 2.60× <code>one</code> (16t) vs v0.1.0</sub>
        <br><sub><b>Time</b> 0.25s → <b>0.04s</b> (<code>rc</code>) · 0.09s → <b>0.02s</b> (<code>n50</code>)</sub>
        <br><sub><b>Memory</b> 102M → <b>102M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> 107/107 + 7/7 98 MiB byte-exact SHA-256</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><b><a href="tools/bedtools-fast/README.md">bedtools-fast</a></b><br><sub>BEDTools v2.31.1<br>Aaron R. Quinlan &amp; Ira M. Hall<br><a href="https://github.com/arq5x/bedtools2">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btq033">Paper</a> · MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-7-4-97-8x.svg" alt="7.4-97.8x"><br><sub>246× <code>genomecov</code> · 36.9× <code>merge</code> · 36.0× <code>coverage</code> (v0.3.0: 1.50× <code>cov/sub</code> 1t · 1.47× <code>sort</code> 8t vs v0.2.0)</sub>
        <br><sub><b>Time</b> 2.00s → <b>0.051s</b> (<code>coverage</code>) · 1.58s → <b>0.041s</b> (<code>merge</code>)</sub>
        <br><sub><b>Memory</b> 183M → <b>83M</b> <code>coverage</code> · 88M <code>intersect</code> (0 VRAM)</sub>
        <br><sub><b>Parity</b> 10/10 480k + 69/69 exact MD5 (1t=16t)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/gcta-fast/README.md">gcta-fast</a></b><br><sub>GCTA v1.93.2 beta (<code>--make-grm</code> / <code>--pca</code> / <code>--mlma</code>)<br>Jian Yang, S. Hong Lee, Michael E. Goddard &amp; Peter M. Visscher<br><a href="https://yanglab.westlake.edu.cn/software/gcta/">Code</a> · <a href="https://doi.org/10.1016/j.ajhg.2010.11.011">Paper</a> · GPL-3.0 / Clean-room MIT</sub></td>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-1-2-35-0x.svg" alt="1.2-35.0x"><br><sub>35.0× GRM <code>c2k</code> · 18.7× <code>c1k</code> · 9.2×/5.3× <code>--pca</code> · 2.56× <code>--mlma</code></sub>
        <br><sub><b>Time</b> 112.51s → <b>3.21s</b> (<code>c2k</code>) · 0.48s → <b>0.09s</b> (PCA)</sub>
        <br><sub><b>Memory</b> <b>101M</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> GRM diff=0.0 · PCA diff=0.0 · MLMA r=1.0000</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-16-7-23-1x.svg" alt="16.7-23.1x"><br><sub>23.1× CU12 · 19.4× CU13 (A5000 FP64 <code>c2k</code>)</sub>
        <br><sub><b>Time</b> 112.51s → <b>4.88s</b> (CU12) · <b>5.79s</b> (CU13)</sub>
        <br><sub><b>Memory</b> CUDA 13/12 (<code>--device gpu</code>)</sub>
        <br><sub><b>Parity</b> 100% SHA-256==CPU</sub>
      </td>
    </tr>
  </tbody>
  <tbody id="python-runners">
    <tr><th colspan="2" align="left"><a name="enzyme-kinetics-and-function"></a>Python · Enzyme kinetics and function</th></tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/catpred-fast/README.md">catpred-fast</a></b><br><sub>CatPred v1.0.0+71 <code>b314a28</code><br>Veda Sheersh Boorla and Costas D. Maranas<br>MIT · <a href="https://github.com/maranasgroup/CatPred">Code</a> · <a href="https://www.nature.com/articles/s41467-025-57215-9">Paper</a></sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-1-6-7-2x.svg" alt="1.6-7.2x"><br><sub>L4</sub>
        <br><sub><b>Time</b> <b>18.96s</b> warm (L4, 250–300p)</sub>
        <br><sub><b>Memory</b> <b>1.82G</b> VRAM (100p)</sub>
        <br><sub><b>Parity</b> Exact length-grouped</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/neutral-approx-31x-slower-vs-l4.svg" alt="~31x slower vs L4"><br><sub>28–34× vs L4 warm · 16t AVX2 (no L40 receipt)</sub>
        <br><sub><b>Time</b> <b>42.89s</b> (20p, 2.14s/seq · 1.56× faster than prior CPU)</sub>
        <br><sub><b>Memory</b> <b>3.7G</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> Exact FP32 (≤2.4e-6)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/proteinfertorch-fast/README.md">proteinfertorch-fast</a></b><br><sub>ProteInferTorch v1.0.0+19 <code>e0fcf83</code><br>Samir Char · ProteInfer by Theo Sanderson, Maxwell L. Bileschi, David Belanger, and Lucy J. Colwell<br>Apache-2.0 · <a href="https://github.com/samirchar/proteinfertorch">Code</a> · <a href="https://doi.org/10.7554/eLife.80942">Paper</a></sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-3-5x.svg" alt="3-5x"><br><sub>16× startup (24.3→1.5s) · L40 / L4</sub>
        <br><sub><b>Time</b> <b>5.30s</b> (L40, 250p) · <b>5.13s</b> (L4)</sub>
        <br><sub><b>Memory</b> <b>0.76G</b> VRAM</sub>
        <br><sub><b>Parity</b> Bit-exact (0.00e+00)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/neutral-5-0x-slower-vs-l40.svg" alt="5.0x slower vs L40"><br><sub>8.3× inf vs L40 · 16t AVX2 (9.42 seq/s)</sub>
        <br><sub><b>Time</b> <b>10.62s</b> (100p, 106ms/seq)</sub>
        <br><sub><b>Memory</b> <b>2.0G</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> Exact FP32 (≤3.3e-6, 100% EC)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/unizyme-fast/README.md">unizyme-fast</a></b><br><sub>UniZyme <code>fd21477</code> + DSSP 2.0.4<br>UniZyme Contributors · DSSP by Wolfgang Kabsch, Christian Sander, and Maarten L. Hekkelman<br>MIT+BSL+Apache · <a href="https://github.com/ZouJoelin/UniZyme">Code</a></sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-2-13x.svg" alt="2.13x"><br><sub>vs Flex · GPU DSSP 2.0.4 (L4)</sub>
        <br><sub><b>Time</b> 32.39s → <b>15.18s</b> (12.4s cached, 25 PDB, L4)</sub>
        <br><sub><b>Memory</b> 4.24G → <b>3.16G</b> head VRAM</sub>
        <br><sub><b>Parity</b> r ≥ 0.99999977 · tm 0.013°C</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/neutral-approx-4-12x-slower-vs-l4.svg" alt="~4-12x slower vs L4"><br><sub>4.0× on 177aa PDBs (~8–12× at 440aa) · 16t</sub>
        <br><sub><b>Time</b> <b>21.79s</b> (9 PDB, 177aa mean)</sub>
        <br><sub><b>Memory</b> <b>~8G</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> pH ≤6.8e-5, Tm ≤1.3e-4</sub>
      </td>
    </tr>
    <tr><th colspan="2" align="left"><a name="protein-properties-and-expression"></a>Python · Protein properties and expression</th></tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/netsolp-fast/README.md">netsolp-fast</a></b><br><sub>NetSolP-1.0 <code>805f48d</code><br>Vineet Thumuluri, Henrik Nielsen et al.<br>BSD-3 · <a href="https://github.com/tvinet/NetSolP-1.0">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btab801">Paper</a></sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-gt-300x.svg" alt="&gt;300x"><br><sub>vs ONNX CPU-fallback (L4)</sub>
        <br><sub><b>Time</b> <b>10.55s</b> warm · 18.9s cold (300p, L4)</sub>
        <br><sub><b>Memory</b> <b>2.4G</b> VRAM</sub>
        <br><sub><b>Parity</b> Exact distilled ESM-1b</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/neutral-67-9x-slower-vs-l4.svg" alt="67.9x slower vs L4"><br><sub>37.9× vs L4 cold · 16t AVX2 (no L40 receipt)</sub>
        <br><sub><b>Time</b> <b>47.76s</b> (20p, 2.39s/seq · 2.14× faster than prior CPU)</sub>
        <br><sub><b>Memory</b> <b>4.2G</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> 6.3e-3 sol vs ORT INT8</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/ephod-fast/README.md">ephod-fast</a></b><br><sub>EpHod v1.0 <code>3afd4bc</code><br>Japheth E. Gado, Matthew Knotts, Ada Y. Shaw et al.<br>MIT · <a href="https://github.com/beckham-lab/EpHod">Code</a> · <a href="https://doi.org/10.1038/s42256-025-01026-6">Paper</a></sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-2-5-3-5x.svg" alt="2.5-3.5x"><br><sub>5.1–10× mmap load · L40 / L4</sub>
        <br><sub><b>Time</b> <b>10.8s</b> (L40, 250p) · <b>12.75s</b> (L4, 300p)</sub>
        <br><sub><b>Memory</b> <b>3.89G</b> VRAM</sub>
        <br><sub><b>Parity</b> Exact ESM-1v + RLAT</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/neutral-34-6x-slower-vs-l40.svg" alt="34.6x slower vs L40"><br><sub>57× inf vs L40 · 16t AVX2 (0.67 seq/s)</sub>
        <br><sub><b>Time</b> <b>29.88s</b> (20p, 1.49s/seq · 1.87× faster than prior CPU)</sub>
        <br><sub><b>Memory</b> <b>4.3G</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> Exact FP32 (max 2.2e-4 vs GPU)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/monoyield-fast/README.md">monoyield-fast</a></b><br><sub>monoyield-predictor v0.1.0 <code>35d0c15</code><br>Kotaro Tsuboyama, Selena Setsu &amp; Tsubo Lab<br>Apache-2.0* · <a href="https://github.com/tsubo-lab/monoyield-predictor">Code</a> · <a href="https://www.biorxiv.org/content/10.64898/2026.11.02.763507v1">Paper</a></sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-2-72x.svg" alt="2.72x"><br><sub>RTX 5090 · 1.22× L4</sub>
        <br><sub><b>Time</b> 101.85s → <b>37.41s</b> (5090) · <b>65.16s</b> (L4, 100p)</sub>
        <br><sub><b>Memory</b> 13.64G → <b>13.63G</b> VRAM</sub>
        <br><sub><b>Parity</b> Exact 0.000000 (2,400 rows)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/neutral-103x-slower-vs-l4.svg" alt="103x slower vs L4"><br><sub>179× vs 5090 · 16t AVX2 (6B×5f BW-bound)</sub>
        <br><sub><b>Time</b> <b>267.6s</b> (4p, 66.9s/seq)</sub>
        <br><sub><b>Memory</b> <b>27.3G</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> Exact FP32 (4/4 finite)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/seq2topt-fast/README.md">seq2topt-fast</a></b><br><sub>Seq2Topt v1.0.0+11 <code>4753678</code><br>Sizhe Qiu, Bo Hu, Jian Zhao, Wei Xu, and Aidong Yang<br>GPL-3.0 · <a href="https://github.com/SizheQiu/Seq2Topt">Code</a> · <a href="https://doi.org/10.1093/bib/bbaf114">Paper</a></sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-1-5-2-6x.svg" alt="1.5-2.6x"><br><sub>L4</sub>
        <br><sub><b>Time</b> <b>5.5–6.0s</b> (300p, 2.0s inf, L4)</sub>
        <br><sub><b>Memory</b> <b>0.43G</b> VRAM</sub>
        <br><sub><b>Parity</b> Exact masked parity</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/neutral-3-0x-slower-vs-l4.svg" alt="3.0x slower vs L4"><br><sub>4.2× inf vs L4 · 16t AVX2 (17.5 seq/s)</sub>
        <br><sub><b>Time</b> <b>5.71s</b> (100p, 57.1ms/seq)</sub>
        <br><sub><b>Memory</b> <b>0.76G</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> Exact FP32 (≤1.4e-5)</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/canya-fast/README.md">canya-fast</a></b><br><sub>CANYA v0.0.3 <code>3a1efce</code><br>Mike Thompson, Ben Lehner, Benedetta Bolognesi et al.<br>MIT · <a href="https://github.com/lehner-lab/canya">Code</a> · <a href="https://www.biorxiv.org/content/10.1101/2024.07.13.603366v2">Paper</a></sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <sub>N/A (CPU TF 2.6)</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/cpu-3-1x.svg" alt="3.1x"><br><sub>vs upstream CPU (4c) · 19.4 seq/s (16t)</sub>
        <br><sub><b>Time</b> 28s → <b>9s</b> (250p, 4c) · <b>5.15s</b> (100p, 16t)</sub>
        <br><sub><b>Memory</b> <b>436–449M</b> RSS (0 VRAM)</sub>
        <br><sub><b>Parity</b> Bit-exact (0.00e+00)</sub>
      </td>
    </tr>
    <tr><th colspan="2" align="left"><a name="membrane-proteins-and-localization"></a>Python · Membrane proteins and localization</th></tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/tmbed-fast/README.md">tmbed-fast</a></b><br><sub>TMbed v1.0.2 <code>8cee893</code><br>Michael Bernhofer and Burkhard Rost<br>Apache-2.0 · <a href="https://github.com/BernhoferM/TMbed">Code</a> · <a href="https://doi.org/10.1186/s12859-022-04873-x">Paper</a></sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-3-0x.svg" alt="3.0x"><br><sub>native ProtT5 · 1.49× Flex (L4)</sub>
        <br><sub><b>Time</b> 74.21s → <b>~24.5s</b> (13.4s cached, 250p, L4)</sub>
        <br><sub><b>Memory</b> 9.24G → <b>3.67G</b> VRAM</sub>
        <br><sub><b>Parity</b> 250/250 exact</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/neutral-19-8x-slower-vs-l4.svg" alt="19.8x slower vs L4"><br><sub>3.0× faster than PyTorch CPU · 16t AVX2</sub>
        <br><sub><b>Time</b> <b>38.85s</b> (20p via native ProtT5; head 0.16s)</sub>
        <br><sub><b>Memory</b> <b>8.3G</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> 4/4 class &amp; seg exact vs GPU</sub>
      </td>
    </tr>
    <tr>
      <td rowspan="2" valign="top"><b><a href="tools/light-attention-fast/README.md">light-attention-fast</a></b><br><sub>Light Attention <code>ab4079f7</code><br>Hannes Stärk, Christian Dallago, Michael Heinzinger, and Burkhard Rost<br>MIT+Apache-2 · <a href="https://github.com/HannesStark/protein-localization">Code</a> · <a href="https://doi.org/10.1093/bioadv/vbab035">Paper</a></sub></td>
      <td valign="top"><sub>🟠 <b>GPU</b></sub> <img height="20" src="assets/badges/gpu-2-9x.svg" alt="2.9x"><br><sub>9× cached · 1.55× Flex (L4)</sub>
        <br><sub><b>Time</b> 48.58s → <b>~16.5s</b> (5.37s cached, 250p, L4)</sub>
        <br><sub><b>Memory</b> 11.12G → <b>3.67G</b> VRAM</sub>
        <br><sub><b>Parity</b> 250/250 class · r=0.99999995</sub>
      </td>
    </tr>
    <tr>
      <td valign="top"><sub>🟢 <b>CPU</b></sub> <img height="20" src="assets/badges/neutral-27-9x-slower-vs-l4.svg" alt="27.9x slower vs L4"><br><sub>uncached native ProtT5 · 16t AVX2</sub>
        <br><sub><b>Time</b> <b>36.89s</b> (20p, 1.84s/seq)</sub>
        <br><sub><b>Memory</b> <b>8.3G</b> RAM (0 VRAM)</sub>
        <br><sub><b>Parity</b> 4/4 class exact (≤6.0e-5 vs GPU)</sub>
      </td>
    </tr>
  </tbody>
</table>

## Python runner notes

<sub>Pure-Python/PyTorch drop-in accelerators that reuse existing upstream model checkpoints without modifying upstream installs. All 10 tools now support hardened multithreaded <code>--cpu --threads N</code> fallback (zero CUDA errors, mixed-length CPU token-budget tuning, safe FP32/AMX-BF16 dispatch, 30/30 unit tests).</sub>

> **Why are speedups lower here (`1.5–7.2×`) than for native Rust/CUDA tools (`10–1,000×`)?**
> - **Frozen GPU-bound PLM GEMMs:** 8 of these 10 tools already ran their dominant compute in cuBLAS/cuDNN on GPU (`ESMC-6B`, `ProtT5-XL`, `ESM-2 650M`, `ESM-1v 650M`, `ESM-2 8M`, `ProteInfer` ResNet-V2). Staying in PyTorch cannot beat tensor-core GEMMs by 100×; the wins come from plumbing, `mmap`/safetensors load (up to `16×` faster startup), length-sorted token budgets, SDPA/FlashAttention, and native `catapro-fast` ProtT5 embeddings (`2.1–3.0×` cold / `9×` cached).
> - **Why `netsolp-fast` is the `>300×` outlier:** Upstream `NetSolP-1.0` shipped quantized ONNX graphs with 264 `DynamicQuantizeLinear`/`MatMulInteger` ops that fell back to CPU on ORT CUDA with `--TOKS_PER_BATCH 1`; decoding into batched PyTorch GPU SDPA eliminated that CPU-fallback cliff.
> - **Python + checkpoint load floor:** On 100–300 sequences, Python/PyTorch/RDKit import and weight load take `1.0–6.0 s` (`20–55%` of total wall time), bounding end-to-end speedup.
> - **CPU fallback vs L40/L4 GPU:** Lightweight CNN/small-PLM models (`seq2topt`, `proteinfertorch`, `canya`) run practically on CPU (`3–5×` slower than GPU, `9–19 seq/s`); 650M–1.2B PLMs run `20–68×` slower on 16-core AVX2 CPU (`0.4–0.7 seq/s`); `monoyield-fast` (`ESMC-6B × 5 folds`) is memory-bandwidth bound on CPU (`103–179×` slower, `27.3G` RAM).

<sub>*Note on <code>monoyield-fast</code>: code is Apache-2.0 (no weights distributed); user-supplied ESMC-6B weights carry EvolutionaryScale's Cambrian Open License (non-commercial). L40 receipts exist for <code>proteinfertorch-fast</code> and <code>ephod-fast</code>; the other GPU rows cite existing L4 / RTX 5090 receipts explicitly.</sub>

## Install a Single Tool

Native tools run on CPU by default. Supported builds use AVX2, AVX-512 or AMX-BF16 where available. Tools with GPU support load CUDA 12 or 13 at runtime. Check the tool page for its device flags (`--device cpu`, `--device gpu`, `--device auto` or `--gpu 1`).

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

## Peak speedups

<p align="center">
  <img src="assets/speedup_overview.svg" alt="FastBio Peak Speedups Overview" width="100%">
</p>
