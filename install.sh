#!/usr/bin/env bash
# Single-tool one-liner installer for jsaldk/fastbio
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/jsaldk/fastbio/main/install.sh | bash -s -- famsa
#   curl -fsSL https://raw.githubusercontent.com/jsaldk/fastbio/main/install.sh | bash -s -- --prefix /opt/fastbio mafft muscle
#   curl -fsSL https://raw.githubusercontent.com/jsaldk/fastbio/main/install.sh | bash -s -- --source famsa
set -euo pipefail

REPO="${FASTBIO_REPO:-jsaldk/fastbio}"
PREFIX="${FASTBIO_PREFIX:-$HOME/.local}"
VERSION="latest"
FROM_SOURCE=0
STANDALONE=0
CPU_ONLY=0
NO_WRAPPER=0
TOOLS=()

ALL_TOOLS=(
  muscle-fast mafft-fast famsa-fast plmc-cuda gemme-fast catapro-fast
  grasp-fast enzymm-fast allmetal3d-fast squidly-fast fieldtools-fast
  kraken2-fast prodigal-fast fasttree-fast emboss-align-fast hmmer-fast
  dssp-fast tmalign-fast lolalign-fast bwamem-fast
  jet2-fast fpocket-fast cdhit-fast clustalo-fast trimal-fast propka-fast
  freesasa-fast bedtools-fast infernal-fast bowtie2-fast mcl-fast cutadapt-fast
  trimmomatic-fast fastqc-fast mash-fast fastani-fast seqtk-fast aragorn-fast
  barrnap-fast fastp-fast kallisto-fast clustalw-fast samtools-fast mmseqs-fast
  blastp-fast bbduk-fast kaiju-fast picard-fast bbmerge-fast bedops-fast
  seqkit-fast mummer-fast newick-utils-fast phylip-fast bcftools-fast fastme-fast
  vsearch-fast glimmer3-fast foldmason-fast foldseek-fast
  hhsuite-fast diamond-fast iqtree-fast minimap2-fast
  tblastn-fast blastn-fast jackhmmer-fast nhmmer-fast fimo-fast viennarna-fast
  psiblast-fast usalign-fast star-fast
  raxml-fast metabat2-fast minced-fast pilercr-fast pear-fast fasta3-fast
  jellyfish-fast ccmpred-fast trnascan-fast hbplus-fast
  msms-fast kmc-fast dialignt-fast blastmask-fast tblastx-fast
  windowmasker-fast rpsblast-fast cdbfasta-fast makeblastdb-fast
  psipred-fast bowtie1-fast deltablast-fast
  varscan-fast velvet-fast idba-fast blastfmt-fast soapdenovo2-fast gffread-fast
  abyss-fast cufflinks-fast gmap-fast canu-fast
  cuffdiff-fast sga-fast bamtools-fast snap-fast
  hmmbuild-fast gcta-fast phmmer-fast ufasta-fast
)

# Visibility affects listings only. Keep the standalone installer self-contained.
list_tools() {
  local tool
  for tool in "${ALL_TOOLS[@]}"; do
    case "$tool" in
      jet2-fast|grasp-fast|msms-fast) continue ;;
      trimal-fast|mcl-fast|newick-utils-fast|phylip-fast|fastme-fast|iqtree-fast|raxml-fast|dialignt-fast) continue ;;
      cutadapt-fast|trimmomatic-fast|fastqc-fast|bbmerge-fast|pear-fast) continue ;;
      mummer-fast|vsearch-fast|jellyfish-fast|kmc-fast|velvet-fast|idba-fast|soapdenovo2-fast) continue ;;
      minimap2-fast|star-fast|bowtie1-fast|gmap-fast|cufflinks-fast) continue ;;
      aragorn-fast|barrnap-fast|glimmer3-fast|fimo-fast|minced-fast|pilercr-fast|gffread-fast) continue ;;
      picard-fast|bedops-fast|bcftools-fast|cdbfasta-fast|varscan-fast) continue ;;
      fastp-fast|bbduk-fast|bwamem-fast|bowtie2-fast|snap-fast|samtools-fast|bamtools-fast) continue ;;
      abyss-fast|canu-fast|sga-fast|kallisto-fast|cuffdiff-fast) continue ;;
    esac
    printf '%s\n' "$tool"
  done
}

usage() {
  cat <<'EOF'
fastbio single-tool installer — install one or more tools without cloning all of fastbio.

Usage:
  install.sh [OPTIONS] <tool> [<tool> ...]

Tools (short alias or full name, ordered by popularity):
  muscle | muscle-fast         MUSCLE 5.3 PPP SIMD + CUDA MSA
  mafft | mafft-fast           MAFFT 7.526 SIMD + CUDA MSA
  famsa | famsa-fast           FAMSA 2.5.2 ultra-scale MSA
  plmc | plmc-cuda             PLMC Potts-model coevolution optimizer
  gemme | gemme-fast           GEMME global epistatic mutational effects
  catapro | catapro-fast       ProtT5-XL + MolT5 + CataPro kinetics
  enzymm | enzymm-fast         EnzyMM 0.3.1 M-CSA 3D catalytic motif matcher
  allmetal3d | allmetal3d-fast AllMetal3D 0.7.3 + Water3D 3D CNN
  squidly | squidly-fast       Squidly 3B + reusable ESM2-3B core
  fieldtools | fieldtools-fast FieldTools MD electric field projection
  kraken2 | kraken2-fast       Kraken 2 k-mer taxonomic read classifier
  prodigal | prodigal-fast     Prodigal 2.6.3 prokaryotic gene finder
  fasttree | fasttree-fast     FastTree 2.1.8 / FastTreeMP approximate-ML trees
  emboss-align | emboss-align-fast  EMBOSS needle / water pairwise alignment
  hmmer | hmmer-fast           HMMER 3.4 hmmsearch / hmmscan / hmmpress
  dssp | mkdssp | dssp-fast    DSSP 2.0.4 secondary structure (mkdssp)
  tmalign | TMalign | tmalign-fast  TM-align 20190822 structure alignment
  lolalign | foldseek-lolalign | lolalign-fast  LoL-align (foldseek --alignment-type 3)
  fpocket | fpocket-fast       fpocket 4.0 protein pocket detection
  cdhit | cd-hit | cdhit-fast  CD-HIT 4.8.1 sequence clustering (cd-hit / cd-hit-est / 2d)
  clustalo | clustalo-fast     Clustal Omega 1.2.4 multiple sequence alignment
  propka | propka3 | propka-fast  PROPKA 3.5.1 empirical protein pKa prediction
  freesasa | freesasa-fast     FreeSASA 2.2.1 Lee-Richards & Shrake-Rupley SASA
  bedtools | bedtools-fast     BEDTools 2.31.1 genomic interval arithmetic (13 subcmds)
  infernal | cmsearch | cmscan | infernal-fast  Infernal 1.1.2 RNA covariance model search
  mash | mash-fast             Mash 2.1 SIMD MinHash sketch/dist/triangle/screen/paste/info
  fastani | fastANI | fastani-fast  FastANI 1.33 SIMD winnowed-MinHash whole-genome ANI (zero GSL)
  seqtk | seqtk-fast           seqtk 1.1 SIMD FASTA/FASTQ toolkit (17 subcommands, .gz)
  clustalw | clustalw2 | clustalw-fast  ClustalW 2.1 SIMD + MT progressive MSA (7 formats)
  mmseqs | mmseqs-fast         MMseqs2 18-8cc5c SIMD + CUDA easy-linclust/cluster/search
  blastp | blastp-fast         NCBI BLAST+ 2.9.0 byte-exact protein search (SIMD + CUDA 13/12)
  kaiju | mkbwt | mkfmi | kaiju-fast  Kaiju SIMD taxonomic read classifier & 8-tool FM-index suite
  seqkit | seqkit-fast         SeqKit v2.8.0 SIMD FASTA/FASTQ toolkit (16 subcommands, zlib-rs)
  foldmason | foldmason-fast   FoldMason 3Di+AA multiple protein structure aligner (easy-msa/structuremsa)
  foldseek | foldseek-fast     Foldseek 3Di+AA structure search/cluster + CUDA 13/12 (createdb/search/cluster)
  hhsuite | hhblits | hhsearch | hhsuite-fast  HH-suite 3.3.0 byte-exact hhblits/hhsearch (SIMD + CUDA 13/12)
  diamond | diamond-fast       DIAMOND 2.1.24 protein search & indexing (makedb/blastp, SIMD + CUDA 13/12)
  tblastn | blastx | tblastn-fast  NCBI BLAST+ 2.9.0 tblastn & blastx (SIMD + CUDA 13/12)
  blastn | megablast | blastn-fast  NCBI BLAST+ 2.9.0 blastn/megablast/dc-megablast (SIMD + CUDA 13/12)
  jackhmmer | jackhmmer-fast   HMMER 3.4 iterative protein search (SIMD + CUDA 13/12)
  nhmmer | hmmbuild | hmmalign | nhmmer-fast  HMMER 3.4 DNA search, build & align (SIMD + CUDA 13/12)
  viennarna | RNAfold | RNAeval | viennarna-fast  ViennaRNA 2.5.1 RNAfold & RNAeval (SIMD + CUDA 13/12)
  psiblast | psiblast-fast     NCBI BLAST+ 2.9.0 PSI-BLAST iterative PSSM search (SIMD + CUDA 13/12)
  usalign | USalign | usalign-fast  US-align 20220511 monomer/multimer/RNA alignment (SIMD + CUDA 13/12)
  metabat2 | metabat2-fast     MetaBAT 2 v2.11.2 metagenomic contig binning (SIMD + CUDA 13/12)
  fasta3 | ssearch | fasta3-fast  FASTA3 v3.4t23 exact Smith-Waterman ssearch & fasta3 (SIMD + CUDA 13/12)
  ccmpred | ccmpred-fast       CCMpred PLM protein coevolutionary contacts (SIMD + CUDA 13/12)
  trnascan | tRNAscan-SE | trnascan-fast  tRNAscan-SE zero-Perl tRNA gene finder (SIMD + CUDA 13/12)
  hbplus | hbplus-fast         HBPLUS v3.2 protein H-bond (.hb2) & contact (.nb2) calculator (SIMD + CUDA 13/12)
  blastmask | segmasker | dustmasker | blastmask-fast  BLAST+ 2.9.0 exact segmasker & dustmasker (SIMD + CUDA 13/12)
  tblastx | tblastx-fast       NCBI BLAST+ 2.9.0 6-frame translated DNA tblastx search (SIMD + CUDA 13/12)
  windowmasker | windowmasker-fast  NCBI BLAST+ 2.9.0 exact genome repeat windowmasker (SIMD + CUDA 13/12)
  rpsblast | rpstblastn | makeprofiledb | rpsblast-fast  NCBI BLAST+ 2.9.0 CDD/PSSM search & DB builder (SIMD + CUDA 13/12)
  makeblastdb | blastdbcmd | makeblastdb-fast  NCBI BLAST+ 2.9.0 exact DB builder & extractor (SIMD + CUDA 13/12)
  psipred | psipass2 | seq2mtx | chkparse | psipred-fast  PSIPRED v4.0 secondary structure predictor (zero weights, SIMD + CUDA 13/12)
  deltablast | deltablast-fast  NCBI BLAST+ 2.9.0 domain-enhanced protein search (SIMD + CUDA 13/12)
  blastfmt | convert2blastmask | blast_formatter | blastfmt-fast  BLAST+ 2.9.0 mask/archive formatter (SIMD + CUDA 13/12)
  hmmbuild | hmmalign | hmmemit | hmmbuild-fast  HMMER 3.4 profile builder, aligner & emitter (SIMD + CUDA 13/12)
  gcta | gcta64 | gcta-fast    GCTA v1.93.2 beta GRM, PCA & MLMA (SIMD + CUDA 13/12)
  phmmer | nhmmscan | hmmfetch | hmmstat | makehmmerdb | phmmer-fast  HMMER 3.4 search & profile utils (SIMD + CUDA 13/12)
  ufasta | ufasta-fast         ufasta 0.0.3 FASTA utilities (SIMD + mmap/writev, pure CPU)
  all                          Install every tool, including additional tools

Options:
  --prefix <DIR>     Install root (binaries go to <DIR>/bin, libs to <DIR>/lib) [default: ~/.local]
  --source           Force sparse-checkout build from source (fetches ONLY tools/<tool>/)
  --standalone       Install a checksum-verified Linux x86_64 executable only (no wrappers or libs)
  --cpu-only         When building from source, skip nvcc CUDA backend
  --version <TAG>    GitHub Release tag to download [default: latest]
  --no-wrapper       Do not install short upstream alias wrappers (e.g. famsa, mafft, muscle)
  --list             Print the default tool list and exit
  --list-all         Print every installable tool name and exit
  -h, --help         Show this help
EOF
}

resolve_tool() {
  case "$1" in
    muscle|muscle5|muscle-fast) echo "muscle-fast:muscle" ;;
    mafft|mafft-fast)           echo "mafft-fast:mafft" ;;
    famsa|famsa2|famsa-fast)    echo "famsa-fast:famsa" ;;
    plmc|plmc-cuda|plmc-fast)   echo "plmc-cuda:plmc" ;;
    gemme|gemme-fast)           echo "gemme-fast:gemme" ;;
    catapro|catapro-fast)       echo "catapro-fast:catapro" ;;
    grasp|grasp-fast)           echo "grasp-fast:grasp" ;;
    enzymm|enzymm-fast)         echo "enzymm-fast:enzymm" ;;
    allmetal3d|allmetal3d-fast) echo "allmetal3d-fast:allmetal3d" ;;
    squidly|squidly-fast)       echo "squidly-fast:squidly" ;;
    fieldtools|fieldtools-fast) echo "fieldtools-fast:fieldtools" ;;
    kraken2|kraken2-fast)       echo "kraken2-fast:kraken2,classify" ;;
    prodigal|prodigal-fast)     echo "prodigal-fast:prodigal" ;;
    fasttree|FastTree|FastTreeMP|fasttree-fast) echo "fasttree-fast:FastTree,FastTreeMP" ;;
    emboss-align|emboss|needle|water|emboss-align-fast) echo "emboss-align-fast:needle,water" ;;
    hmmer|hmmer3|hmmsearch|hmmscan|hmmpress|hmmer-fast) echo "hmmer-fast:hmmsearch,hmmscan,hmmpress" ;;
    dssp|mkdssp|dssp-fast|mkdssp-fast) echo "dssp-fast:mkdssp" ;;
    tmalign|TMalign|tm-align|tmalign-fast) echo "tmalign-fast:TMalign" ;;
    lolalign|lol-align|foldseek-lolalign|lolalign-fast) echo "lolalign-fast:foldseek-lolalign" ;;
    bwa|bwamem|bwa-mem|bwamem-fast) echo "bwamem-fast:bwa" ;;
    jet2|jet2-fast)             echo "jet2-fast:jet2-fast" ;;
    fpocket|fpocket-fast)       echo "fpocket-fast:fpocket" ;;
    cdhit|cd-hit|cd-hit-est|cd-hit-2d|cd-hit-est-2d|cdhit-fast) echo "cdhit-fast:cd-hit,cd-hit-est,cd-hit-2d,cd-hit-est-2d" ;;
    clustalo|clustal-omega|clustalo-fast) echo "clustalo-fast:clustalo" ;;
    trimal|trimAl|trimal-fast)  echo "trimal-fast:trimal" ;;
    propka|propka3|propka-fast) echo "propka-fast:propka3" ;;
    freesasa|freesasa-fast)     echo "freesasa-fast:freesasa" ;;
    bedtools|bedtools-fast)     echo "bedtools-fast:bedtools" ;;
    infernal|cmsearch|cmscan|infernal-fast) echo "infernal-fast:cmsearch,cmscan" ;;
    bowtie2|bowtie2-build|bowtie2-fast) echo "bowtie2-fast:bowtie2,bowtie2-build" ;;
    mcl|mcl-fast)               echo "mcl-fast:mcl" ;;
    cutadapt|cutadapt-fast)     echo "cutadapt-fast:cutadapt" ;;
    trimmomatic|trimmomatic-fast) echo "trimmomatic-fast:trimmomatic" ;;
    fastqc|fastqc-fast)         echo "fastqc-fast:fastqc" ;;
    mash|mash-fast)             echo "mash-fast:mash" ;;
    fastani|fastANI|FastANI|fastani-fast) echo "fastani-fast:fastANI" ;;
    seqtk|seqtk-fast)           echo "seqtk-fast:seqtk" ;;
    aragorn|aragorn-fast)       echo "aragorn-fast:aragorn" ;;
    barrnap|barrnap-fast)       echo "barrnap-fast:barrnap" ;;
    fastp|fastp-fast)           echo "fastp-fast:fastp" ;;
    kallisto|kallisto-fast)     echo "kallisto-fast:kallisto" ;;
    clustalw|clustalw2|clustalw-fast|clustalw2-fast) echo "clustalw-fast:clustalw2" ;;
    samtools|samtools-fast)     echo "samtools-fast:samtools" ;;
    mmseqs|mmseqs2|mmseqs-fast) echo "mmseqs-fast:mmseqs" ;;
    blastp|blastp-fast)         echo "blastp-fast:blastp" ;;
    bbduk|bbduk.sh|bbduk-fast)  echo "bbduk-fast:bbduk.sh" ;;
    kaiju|kaijup|kaijux|mkbwt|mkfmi|kaijuReport|addTaxonNames|mergeOutputs|kaiju-fast) echo "kaiju-fast:kaiju" ;;
    picard|picard-fast)         echo "picard-fast:picard" ;;
    bbmerge|bbmerge.sh|bbmerge-fast) echo "bbmerge-fast:bbmerge.sh" ;;
    bedops|sort-bed|bedmap|closest-features|bedextract|bedops-fast) echo "bedops-fast:bedops,sort-bed,bedmap,closest-features,bedextract" ;;
    seqkit|seqkit-fast)         echo "seqkit-fast:seqkit" ;;
    mummer|nucmer|delta-filter|show-coords|show-snps|mummer-fast) echo "mummer-fast:mummer,nucmer,delta-filter,show-coords,show-snps" ;;
    newick-utils|newick_utils|nw_stats|nw_labels|nw_distance|nw_reroot|nw_prune|nw_clade|nw_topology|nw_order|nw_condense|nw_rename|nw_trim|nw_indent|newick-utils-fast) echo "newick-utils-fast:nw_stats,nw_labels,nw_distance,nw_reroot,nw_prune,nw_clade,nw_topology,nw_order,nw_condense,nw_rename,nw_trim,nw_indent" ;;
    phylip|neighbor|dnadist|protdist|seqboot|consense|phylip-fast) echo "phylip-fast:neighbor,dnadist,protdist,seqboot,consense" ;;
    bcftools|bcftools-fast)     echo "bcftools-fast:bcftools" ;;
    fastme|fastme-fast)         echo "fastme-fast:fastme" ;;
    vsearch|vsearch-fast)       echo "vsearch-fast:vsearch" ;;
    glimmer3|build-icm|long-orfs|extract|multi-extract|glimmer3-fast) echo "glimmer3-fast:glimmer3,build-icm,long-orfs,extract,multi-extract" ;;
    foldmason|foldmason-fast)   echo "foldmason-fast:foldmason" ;;
    foldseek|foldseek-fast)     echo "foldseek-fast:foldseek" ;;
    hhsuite|hhblits|hhsearch|hhsuite-fast) echo "hhsuite-fast:hhblits,hhsearch" ;;
    diamond|diamond-fast)       echo "diamond-fast:diamond" ;;
    iqtree|iqtree2|iqtree-fast) echo "iqtree-fast:iqtree" ;;
    minimap2|minimap2-fast)     echo "minimap2-fast:minimap2" ;;
    tblastn|blastx|tblastn-fast|blastx-fast) echo "tblastn-fast:tblastn,blastx" ;;
    blastn|megablast|blastn-fast) echo "blastn-fast:blastn" ;;
    jackhmmer|jackhmmer-fast) echo "jackhmmer-fast:jackhmmer" ;;
    nhmmer|nhmmer-fast)         echo "nhmmer-fast:nhmmer" ;;
    fimo|mast|fimo-fast|mast-fast) echo "fimo-fast:fimo,mast" ;;
    viennarna|RNAfold|RNAeval|rnafold|rnaeval|viennarna-fast) echo "viennarna-fast:RNAfold,RNAeval" ;;
    psiblast|psiblast-fast)     echo "psiblast-fast:psiblast" ;;
    usalign|USalign|usalign-fast|USalign-fast) echo "usalign-fast:USalign" ;;
    star|STAR|star-fast|STAR-fast) echo "star-fast:STAR" ;;
    raxml|raxmlHPC|raxmlHPC-PTHREADS|raxmlHPC-PTHREADS-AVX|raxmlHPC-AVX|raxml-fast) echo "raxml-fast:raxmlHPC,raxmlHPC-PTHREADS,raxmlHPC-PTHREADS-AVX,raxmlHPC-AVX" ;;
    metabat2|metabat2-fast)     echo "metabat2-fast:metabat2" ;;
    minced|minced-fast)         echo "minced-fast:minced" ;;
    pilercr|pilercr-fast)       echo "pilercr-fast:pilercr" ;;
    pear|pear-fast)             echo "pear-fast:pear" ;;
    fasta3|fasta34|ssearch|ssearch34|fasta3-fast|ssearch-fast) echo "fasta3-fast:ssearch,ssearch34,fasta3,fasta34" ;;
    jellyfish|jellyfish-fast)   echo "jellyfish-fast:jellyfish" ;;
    ccmpred|ccmpred-fast)       echo "ccmpred-fast:ccmpred" ;;
    trnascan|tRNAscan-SE|trnascan-fast|tRNAscan-SE-fast) echo "trnascan-fast:tRNAscan-SE" ;;
    hbplus|hbplus-fast)         echo "hbplus-fast:hbplus" ;;
    msms|msms-fast)             echo "msms-fast:msms" ;;
    kmc|kmc_dump|kmc_tools|kmc-fast) echo "kmc-fast:kmc,kmc_dump,kmc_tools" ;;
    dialignt|dialign-t|dialignt-fast|dialign-t-fast) echo "dialignt-fast:dialign-t" ;;
    blastmask|segmasker|dustmasker|blastmask-fast|segmasker-fast|dustmasker-fast) echo "blastmask-fast:segmasker,dustmasker" ;;
    tblastx|tblastx-fast)       echo "tblastx-fast:tblastx" ;;
    windowmasker|windowmasker-fast) echo "windowmasker-fast:windowmasker" ;;
    rpsblast|rpstblastn|makeprofiledb|rpsblast-fast|rpstblastn-fast|makeprofiledb-fast) echo "rpsblast-fast:rpsblast,rpstblastn,makeprofiledb" ;;
    cdbfasta|cdbyank|cdbfasta-fast|cdbyank-fast) echo "cdbfasta-fast:cdbfasta,cdbyank" ;;
    makeblastdb|blastdbcmd|makeblastdb-fast|blastdbcmd-fast) echo "makeblastdb-fast:makeblastdb,blastdbcmd" ;;
    psipred|psipass2|seq2mtx|chkparse|psipred-fast) echo "psipred-fast:psipred,psipass2,seq2mtx,chkparse" ;;
    bowtie|bowtie1|bowtie-build|bowtie1-fast) echo "bowtie1-fast:bowtie,bowtie-build" ;;
    deltablast|deltablast-fast) echo "deltablast-fast:deltablast" ;;
    varscan|varscan-fast)       echo "varscan-fast:varscan" ;;
    velvet|velveth|velvetg|velvet-fast) echo "velvet-fast:velveth,velvetg" ;;
    idba|idba_ud|fq2fa|idba-fast) echo "idba-fast:idba_ud,fq2fa" ;;
    blastfmt|convert2blastmask|blast_formatter|blastfmt-fast) echo "blastfmt-fast:convert2blastmask,blast_formatter" ;;
    soapdenovo2|SOAPdenovo-63mer|soapdenovo2-fast) echo "soapdenovo2-fast:SOAPdenovo-63mer,soapdenovo2" ;;
    gffread|cuffcompare|gffread-fast) echo "gffread-fast:gffread,cuffcompare" ;;
    abyss|ABYSS|abyss-fast)     echo "abyss-fast:ABYSS" ;;
    cufflinks|cufflinks-fast)   echo "cufflinks-fast:cufflinks" ;;
    gmap|gsnap|gmap_build|gmap-fast|gsnap-fast|gmap_build-fast) echo "gmap-fast:gmap,gsnap,gmap_build" ;;
    canu|canu-fast)             echo "canu-fast:canu" ;;
    cuffdiff|cuffquant|cuffnorm|cuffdiff-fast) echo "cuffdiff-fast:cuffdiff,cuffquant,cuffnorm" ;;
    sga|sga-fast)               echo "sga-fast:sga" ;;
    bamtools|bamtools-fast)     echo "bamtools-fast:bamtools" ;;
    snap|snap-fast)             echo "snap-fast:snap" ;;
    hmmbuild|hmmalign|hmmemit|hmmbuild-fast) echo "hmmbuild-fast:hmmbuild,hmmalign,hmmemit" ;;
    gcta|gcta64|gcta-fast)      echo "gcta-fast:gcta64" ;;
    phmmer|nhmmscan|hmmfetch|hmmstat|makehmmerdb|phmmer-fast) echo "phmmer-fast:phmmer,nhmmscan,hmmfetch,hmmstat,makehmmerdb" ;;
    ufasta|ufasta-fast)         echo "ufasta-fast:ufasta" ;;
    *) echo "" ;;
  esac
}

# Executable name inside the release tarball / cargo target dir (differs from the tool name for dssp-fast).
tool_bin() {
  case "$1" in
    dssp-fast) echo "mkdssp-fast" ;;
    *)         echo "$1" ;;
  esac
}

# Install every upstream-name wrapper listed (comma-separated) from <wrapper_dir>.
install_wrappers() {
  local wrapper_dir="$1" aliases="$2" a
  [[ "$NO_WRAPPER" -eq 0 ]] || return 0
  IFS=',' read -r -a _aliases <<< "$aliases"
  for a in "${_aliases[@]}"; do
    if [[ -f "$wrapper_dir/$a" ]]; then
      install -m 0755 "$wrapper_dir/$a" "$BIN_DIR/$a"
    fi
  done
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)     PREFIX="$2"; shift 2 ;;
    --prefix=*)   PREFIX="${1#--prefix=}"; shift ;;
    --source)     FROM_SOURCE=1; shift ;;
    --standalone) STANDALONE=1; shift ;;
    --cpu-only)   CPU_ONLY=1; shift ;;
    --version)    VERSION="$2"; shift 2 ;;
    --version=*)  VERSION="${1#--version=}"; shift ;;
    --no-wrapper) NO_WRAPPER=1; shift ;;
    --list)       list_tools; exit 0 ;;
    --list-all)   printf '%s\n' "${ALL_TOOLS[@]}"; exit 0 ;;
    -h|--help)    usage; exit 0 ;;
    all)          TOOLS+=("${ALL_TOOLS[@]}"); shift ;;
    -*)           echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    *)            TOOLS+=("$1"); shift ;;
  esac
done

if [[ ${#TOOLS[@]} -eq 0 ]]; then
  usage >&2
  exit 2
fi

BIN_DIR="$PREFIX/bin"
LIB_DIR="$PREFIX/lib"

AUTH_TOKEN="${GITHUB_TOKEN:-${GH_TOKEN:-}}"
OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"

if [[ "$STANDALONE" -eq 1 ]]; then
  if [[ "$FROM_SOURCE" -eq 1 || "$CPU_ONLY" -eq 1 || "$OS" != linux || "$ARCH" != x86_64 ]]; then
    echo "Error: --standalone requires a Linux x86_64 release without --source or --cpu-only." >&2
    exit 2
  fi
else
  mkdir -p "$BIN_DIR" "$LIB_DIR"
fi

TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/fastbio-install.XXXXXX")"
trap 'rm -rf "$TMPDIR"' EXIT

download_asset() {
  local asset="$1"
  local out="$TMPDIR/$asset"

  if [[ -n "$AUTH_TOKEN" ]]; then
    # Use GitHub API for authenticated (including private) release asset download
    local api_url
    if [[ "$VERSION" == "latest" ]]; then
      api_url="https://api.github.com/repos/$REPO/releases/latest"
    else
      api_url="https://api.github.com/repos/$REPO/releases/tags/$VERSION"
    fi
    local asset_url
    asset_url="$(curl -fsSL -H "Authorization: Bearer $AUTH_TOKEN" -H "Accept: application/vnd.github+json" "$api_url" \
      | python3 -c "import json,sys; d=json.load(sys.stdin); print(next((a['url'] for a in d.get('assets',[]) if a['name']=='$asset'), ''))" 2>/dev/null || true)"
    if [[ -n "$asset_url" ]]; then
      curl -fsSL -H "Authorization: Bearer $AUTH_TOKEN" -H "Accept: application/octet-stream" "$asset_url" -o "$out" && return 0
    fi
    return 1
  else
    local url
    if [[ "$VERSION" == "latest" ]]; then
      url="https://github.com/$REPO/releases/latest/download/$asset"
    else
      url="https://github.com/$REPO/releases/download/$VERSION/$asset"
    fi
    curl -fsSL "$url" -o "$out" 2>/dev/null && return 0
    return 1
  fi
}

install_standalone() {
  local asset="$1-linux-x86_64" bin expected actual header stage
  bin="$(tool_bin "$1")"
  # Use one manifest for the entire invocation, even if latest changes mid-install.
  if [[ ! -f "$TMPDIR/SHA256SUMS" ]] && ! download_asset SHA256SUMS; then
    echo "Error: missing SHA256SUMS for $VERSION." >&2
    exit 1
  fi
  expected="$(awk -v name="$asset" 'NF == 2 {sub(/^\*/, "", $2); sub(/^\.\//, "", $2); if ($2 == name) print $1}' "$TMPDIR/SHA256SUMS")"
  if [[ ! "$expected" =~ ^[[:xdigit:]]{64}$ ]] || ! download_asset "$asset"; then
    echo "Error: missing standalone asset or unique checksum for $asset in $VERSION." >&2
    exit 1
  fi
  actual="$(sha256sum < "$TMPDIR/$asset")"
  if [[ "${actual%% *}" != "${expected,,}" ]]; then
    echo "Error: checksum mismatch for $asset." >&2
    exit 1
  fi
  # ELF64, little-endian, executable or PIE, EM_X86_64, nonzero entry point.
  header="$(od -An -v -tx1 -N64 "$TMPDIR/$asset" | tr -d '[:space:]')"
  if [[ ${#header} -ne 128 || ${header:0:14} != 7f454c46020101 ||
        ${header:32:8} != 0[23]003e00 || ${header:48:16} == 0000000000000000 ]]; then
    echo "Error: expected a Linux x86_64 ELF executable for $asset." >&2
    exit 1
  fi
  mkdir -p "$BIN_DIR"
  stage="$(mktemp "$BIN_DIR/.$bin.XXXXXX")"
  if ! install -m 0755 "$TMPDIR/$asset" "$stage" || ! mv -fT "$stage" "$BIN_DIR/$bin"; then
    rm -f "$stage"
    exit 1
  fi
  echo "  -> installed $BIN_DIR/$bin"
}

install_from_tarball() {
  local tool="$1"
  local alias_name="$2"
  local tarball="$TMPDIR/${tool}-linux-x86_64.tar.gz"
  local stage="$TMPDIR/extract-$tool"
  mkdir -p "$stage"
  tar -xzf "$tarball" -C "$stage"

  # Install main binary + any CUDA/C shared libraries into BIN_DIR and symlink .so into LIB_DIR
  local bin
  bin="$(tool_bin "$tool")"
  if [[ -f "$stage/bin/$bin" ]]; then
    install -m 0755 "$stage/bin/$bin" "$BIN_DIR/$bin"
  fi
  for so in "$stage"/bin/*.so "$stage"/lib/*.so; do
    [[ -f "$so" ]] || continue
    local base
    base="$(basename "$so")"
    install -m 0755 "$so" "$BIN_DIR/$base"
    ln -sfn "$BIN_DIR/$base" "$LIB_DIR/$base"
  done
  install_wrappers "$stage/wrappers" "$alias_name"
  # For mafft-fast, also expose standard mafft-* mode aliases if wrapper installed
  if [[ "$NO_WRAPPER" -eq 0 && "$tool" == "mafft-fast" && -f "$BIN_DIR/mafft" ]]; then
    for m in mafft-linsi mafft-ginsi mafft-einsi mafft-fftns mafft-fftnsi mafft-nwns mafft-nwnsi; do
      ln -sfn "$BIN_DIR/mafft-fast" "$BIN_DIR/$m"
    done
  fi
  echo "  -> installed $tool (+ CUDA libs if present) into $BIN_DIR"
}

install_from_source() {
  local tool="$1"
  local alias_name="$2"
  command -v git >/dev/null || { echo "Error: git is required for --source builds" >&2; exit 1; }
  command -v cargo >/dev/null || { echo "Error: cargo (Rust >= 1.75) is required for --source builds" >&2; exit 1; }

  local src="$TMPDIR/src-$tool"
  local repo_url="https://github.com/$REPO.git"
  if [[ -n "$AUTH_TOKEN" ]]; then
    repo_url="https://x-access-token:${AUTH_TOKEN}@github.com/$REPO.git"
  fi

  echo "  -> sparse-checkout tools/$tool from $REPO (skipping all other tools)..."
  git clone --depth=1 --filter=blob:none --sparse --quiet "$repo_url" "$src"
  git -C "$src" sparse-checkout set "tools/$tool" wrappers

  local tdir="$src/tools/$tool"
  if [[ "$CPU_ONLY" -eq 1 ]]; then
    export FAMSA_SKIP_CUDA=1
  fi

  echo "  -> building $tool with cargo --release..."
  local bin
  bin="$(tool_bin "$tool")"
  (cd "$tdir" && cargo build --release)
  install -m 0755 "$tdir/target/release/$bin" "$BIN_DIR/$bin"

  for so in "$tdir"/target/release/*.so; do
    [[ -f "$so" ]] || continue
    local base
    base="$(basename "$so")"
    install -m 0755 "$so" "$BIN_DIR/$base"
    ln -sfn "$BIN_DIR/$base" "$LIB_DIR/$base"
  done

  if [[ -d "$tdir/wrappers" ]]; then
    install_wrappers "$tdir/wrappers" "$alias_name"
  else
    install_wrappers "$src/wrappers" "$alias_name"
  fi
  echo "  -> built & installed $tool into $BIN_DIR"
}

for req in "${TOOLS[@]}"; do
  resolved="$(resolve_tool "$req")"
  if [[ -z "$resolved" ]]; then
    echo "Error: unknown tool '$req'. Run with --list-all to see valid names." >&2
    exit 2
  fi
  tool="${resolved%%:*}"
  alias_name="${resolved##*:}"
  if [[ "$STANDALONE" -eq 1 ]]; then
    install_standalone "$tool"
    continue
  fi
  echo "==> Installing $tool (alias: $alias_name)..."

  if [[ "$FROM_SOURCE" -eq 0 && "$OS" == "linux" && "$ARCH" == "x86_64" ]]; then
    if download_asset "${tool}-linux-x86_64.tar.gz"; then
      install_from_tarball "$tool" "$alias_name"
      continue
    else
      echo "  (no prebuilt tarball available; falling back to sparse-checkout source build)"
    fi
  fi
  install_from_source "$tool" "$alias_name"
done

echo ""
echo "Done! Ensure $BIN_DIR is on your PATH:"
echo "  export PATH=\"$BIN_DIR:\$PATH\""
