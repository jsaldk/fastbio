# Drop-In Upstream CLI Wrappers

These lightweight, portable shims expose the **exact command-line syntax of the original upstream tools** while executing the corresponding `fastbio` native binaries from `PATH` (or `$FASTBIO_BIN_DIR`).

| Wrapper | Upstream CLI Syntax Supported | Underlying `fastbio` Binary |
| :--- | :--- | :--- |
| `wrappers/muscle` | `muscle -align in.fa -output out.afa [-threads N]` (plus MUSCLE v3 `-in`/`-out`) | `muscle-fast` |
| `wrappers/mafft` | `mafft [--localpair --maxiterate 1000] [--thread N] in.fa > out.fa` | `mafft-fast` |
| `wrappers/famsa` | Identical natively (`famsa -v input.fasta output.aln`) | `famsa-fast` |
| `wrappers/plmc` | Identical natively (`plmc -le 16.0 -lh 0.01 -m 100 -g -c out.ec msa.a3m`) | `plmc-cuda` |
| `wrappers/gemme` | `gemme <msa.fasta> [-r input -f <msa.fasta>] [-m muts.txt] [--jet-res <trace.res>] [-t N] [--device auto\|cuda\|cpu]` | `gemme-fast` |
| `wrappers/catapro` | `catapro -inp_fpath in.csv -model_dpath dir -batch_size 64 -device cuda:0 -out_fpath out.csv` | `catapro-fast` |
| `wrappers/enzymm` | Identical natively (`enzymm -i prot.pdb -o out.tsv ...`) | `enzymm-fast` |
| `wrappers/allmetal3d` | `allmetal3d -i prot.pdb -a all -m fast -c "A10" -r 8.0 -t 7.0 -p 0.25 -b 4 -o out/` | `allmetal3d-fast` |
| `wrappers/squidly` | `squidly run in.fasta esm2_t36_3B_UR50D [out_dir] [run_name]` | `squidly-fast` |
| `wrappers/fieldtools` | `fieldtools -nc traj.nc -parm top.parm7 -target targets.dat [-exclude_atoms ex.dat] -out f.pkl [-energy_out e.pkl] [--device auto\|cuda\|cpu]` | `fieldtools-fast` |
| `wrappers/kraken2`, `wrappers/classify` | `kraken2 --db DB --threads 16 --report r.kreport --output o.kraken [--paired] reads.fq` (also the bare `classify` executable) | `kraken2-fast` |
| `wrappers/prodigal` | `prodigal -i genome.fna -o genes.gbk -a proteins.faa -d genes.fna [-p meta] [-f gff]` | `prodigal-fast` |
| `wrappers/FastTree`, `wrappers/FastTreeMP` | `FastTree -lg -gamma aln.fa > tree.nwk` (FastTreeMP: set `OMP_NUM_THREADS`) | `fasttree-fast` |
| `wrappers/needle`, `wrappers/water` | `needle -asequence a.fa -bsequence db.fa -gapopen 10 -gapextend 0.5 -outfile out.needle` (same for `water`) | `emboss-align-fast` |
| `wrappers/hmmsearch`, `wrappers/hmmscan`, `wrappers/hmmpress` | `hmmsearch --cpu 16 --tblout hits.tbl -E 1e-5 Pfam-A.hmm seqs.fa` (same for `hmmscan`, `hmmpress -f db.hmm`) | `hmmer-fast` |
| `wrappers/mkdssp` | `mkdssp -i 1crn.pdb -o 1crn.dssp` (identical to DSSP 2.0.4; also `-i <dir\|list> -o <dir> [--threads N] [--device auto\|cuda\|cpu]`) | `dssp-fast` (`mkdssp-fast`) |
| `wrappers/TMalign` | `TMalign a.pdb b.pdb [-a T] [-L N] [-d D] [-m matrix.txt]` (identical to TM-align 20190822; also `-dir <dir> list`, `-dir2 <dir> list` batch, `--threads N`, `--device auto\|cuda\|cpu`) | `tmalign-fast` |
| `wrappers/foldseek-lolalign` | `foldseek-lolalign easy-search query.pdb targets/ res.m8 tmp --alignment-type 3 [--exhaustive-search 1 -e inf] [--lolalign-multidomain 0\|1] [--threads N] [--device auto\|cuda\|cpu]` (identical rows to Foldseek LoL-align; other commands / alignment types go to `$FOLDSEEK_BIN`, default `foldseek`) | `lolalign-fast` |
| `wrappers/bwa` | `bwa index ref.fa` and `bwa mem -t 16 [-R RG] ref.fa r1.fq.gz [r2.fq.gz] > out.sam` (identical SAM and index files to BWA 0.7.17; also `--device auto\|cuda\|cpu`, `--info`) | `bwamem-fast` |

<details>
<summary>Additional wrappers</summary>

| Wrapper | Upstream CLI Syntax Supported | Underlying `fastbio` Binary |
| :--- | :--- | :--- |
| `wrappers/grasp` | `grasp predict ...` | `grasp-fast` |

</details>

## Accelerated Python / PyTorch Drop-In Runners

Portable launchers for the Python/PyTorch drop-in runners under `tools/` (override interpreter with `FASTBIO_PYTHON`):

| Wrapper | Direct CLI Syntax | Underlying Runner |
| :--- | :--- | :--- |
| `wrappers/catpred` | `catpred --fasta in.faa --substrate sub.smi --checkpoints DIR --catpred DIR --out out.tsv` | `tools/catpred-fast/catpred_fast.py` |
| `wrappers/ephod` | `ephod --fasta in.faa --out out.csv [--precision fp16]` | `tools/ephod-fast/ephod_fast.py` |
| `wrappers/netsolp` | `netsolp --fasta in.faa --out out.tsv --models-dir DIR` | `tools/netsolp-fast/netsolp_fast.py` |
| `wrappers/proteinfertorch` | `proteinfertorch --input in.faa --weights-dir DIR --out-tsv out.tsv` | `tools/proteinfertorch-fast/proteinfertorch_ec_fast.py` |
| `wrappers/monoyield` | `monoyield --fasta in.faa --tool DIR --out out.tsv --dtype bfloat16` | `tools/monoyield-fast/monoyield_fast.py` |
| `wrappers/tmbed` | `tmbed --fasta in.faa --model-dir DIR --work ./work --out out.tsv` | `tools/tmbed-fast/tmbed_run.py` |
| `wrappers/light-attention` | `light-attention --fasta in.faa --model-dir DIR --checkpoint ckpt.pt --out out.tsv` | `tools/light-attention-fast/localisation_run.py` |
| `wrappers/unizyme` | `unizyme --fasta in.faa --unizyme DIR --structures ./pdbs --work ./work --out out.tsv` | `tools/unizyme-fast/unizyme_run.py` |
| `wrappers/seq2topt` | `seq2topt --fasta in.faa --code DIR --weights w.pth --esm esm.pt --out out.tsv` | `tools/seq2topt-fast/seq2topt_run.py` |
| `wrappers/canya` | `canya --fasta in.faa --out out.tsv` | `tools/canya-fast/canya_run.py` |
