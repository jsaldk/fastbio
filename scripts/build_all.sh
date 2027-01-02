#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_BIN="$ROOT/dist/bin"

CPU_ONLY=0
TRANSFER_TOOLS=0
SELECTED=()
for arg in "$@"; do
  case "$arg" in
    --cpu-only) CPU_ONLY=1 ;;
    cpfast|mvfast|scpfast) TRANSFER_TOOLS=1 ;;
    -h|--help)
      echo "Usage: scripts/build_all.sh [--cpu-only] [TOOL ...]"
      echo "By default, build the scientific suite. Specify cpfast, mvfast or scpfast to build all three"
      echo "Linux transfer utilities with make, g++ 9+, OpenSSL headers and static libcrypto.a."
      exit 0 ;;
    *) SELECTED+=("$arg") ;;
  esac
done

mkdir -p "$DIST_BIN"
if [ "$TRANSFER_TOOLS" -eq 1 ]; then
  [ "$(uname -s)" = Linux ] || { echo "cpfast, mvfast and scpfast require Linux" >&2; exit 1; }
  make -C "$ROOT/tools/cpfast" install BINDIR="$DIST_BIN"
  if [ "${#SELECTED[@]}" -eq 0 ]; then exit 0; fi
fi

echo "=== Building fastbio unified CLI ==="
(cd "$ROOT/cli" && cargo build --release)
CLI_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/cli/target}"
cp "$CLI_TARGET_DIR/release/fastbio" "$DIST_BIN/fastbio"

ALL_TOOLS=(muscle-fast mafft-fast famsa-fast plmc-cuda gemme-fast catapro-fast grasp-fast enzymm-fast allmetal3d-fast squidly-fast fieldtools-fast kraken2-fast prodigal-fast fasttree-fast emboss-align-fast hmmer-fast dssp-fast tmalign-fast lolalign-fast bwamem-fast jet2-fast fpocket-fast cdhit-fast clustalo-fast trimal-fast propka-fast freesasa-fast bedtools-fast infernal-fast bowtie2-fast mcl-fast cutadapt-fast trimmomatic-fast fastqc-fast mash-fast fastani-fast seqtk-fast aragorn-fast barrnap-fast fastp-fast kallisto-fast clustalw-fast samtools-fast mmseqs-fast blastp-fast bbduk-fast kaiju-fast picard-fast bbmerge-fast bedops-fast seqkit-fast mummer-fast newick-utils-fast phylip-fast bcftools-fast fastme-fast vsearch-fast glimmer3-fast foldmason-fast foldseek-fast hhsuite-fast diamond-fast iqtree-fast minimap2-fast tblastn-fast blastn-fast jackhmmer-fast nhmmer-fast fimo-fast viennarna-fast psiblast-fast usalign-fast star-fast raxml-fast metabat2-fast minced-fast pilercr-fast pear-fast fasta3-fast jellyfish-fast ccmpred-fast trnascan-fast hbplus-fast msms-fast kmc-fast dialignt-fast blastmask-fast tblastx-fast windowmasker-fast rpsblast-fast cdbfasta-fast makeblastdb-fast psipred-fast bowtie1-fast deltablast-fast varscan-fast velvet-fast idba-fast blastfmt-fast soapdenovo2-fast gffread-fast abyss-fast cufflinks-fast gmap-fast canu-fast cuffdiff-fast sga-fast bamtools-fast snap-fast hmmbuild-fast gcta-fast phmmer-fast)
if [ "${#SELECTED[@]}" -eq 0 ]; then
  TOOLS=("${ALL_TOOLS[@]}")
else
  TOOLS=("${SELECTED[@]}")
fi

# Executable name inside tools/<tool>/target/release (differs from the tool name for dssp-fast).
tool_bin() {
  case "$1" in
    dssp-fast) echo "mkdssp-fast" ;;
    *)         echo "$1" ;;
  esac
}

for tool in "${TOOLS[@]}"; do
  if [ "$tool" = "prodigal-fast" ] && [ ! -r "$ROOT/tools/prodigal-fast/third_party/prodigal/training.c" ] && [ -z "${PRODIGAL_UPSTREAM_DIR:-}" ]; then
    echo "=== Fetching upstream Prodigal v2.6.3 sources (metagenomic models are generated at build time) ==="
    bash "$ROOT/tools/prodigal-fast/scripts/fetch_upstream.sh"
  fi
  if [ "$tool" = "hhsuite-fast" ] && [ ! -r "$ROOT/tools/hhsuite-fast/data/context_data.crf" ]; then
    echo "=== Fetching upstream HH-suite v3.3.0 context_data.crf ==="
    bash "$ROOT/tools/hhsuite-fast/scripts/fetch_upstream_data.sh"
  fi
  echo "=== Building $tool (Rust + C CPU backends) ==="
  (cd "$ROOT/tools/$tool" && cargo build --release)
  TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/tools/$tool/target}"
  bin="$(tool_bin "$tool")"
  cp "$TARGET_DIR/release/$bin" "$DIST_BIN/$bin"
  lib_so="$TARGET_DIR/release/lib${tool//-/_}.so"
  if [ -f "$lib_so" ]; then
    cp "$lib_so" "$DIST_BIN/"
  fi
done

if [ "$CPU_ONLY" -eq 0 ] && command -v nvcc >/dev/null 2>&1; then
  echo "=== nvcc detected: building optional CUDA shared libraries ==="
  ARCH_FLAGS="${FASTBIO_CUDA_ARCHS:--gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90}"
  build_cuda() {
    local tool="$1" cu="$2" out="$3" libs="$4"
    echo "  nvcc -> $out"
    # shellcheck disable=SC2086
    nvcc -O3 --shared -Xcompiler -fPIC $ARCH_FLAGS \
      -I "$ROOT/tools/$tool/csrc" "$ROOT/tools/$tool/csrc/$cu" \
      -o "$DIST_BIN/$out" $libs
  }
  for tool in "${TOOLS[@]}"; do
    case "$tool" in
      muscle-fast)    build_cuda muscle-fast    muscle_cuda.cu    libmuscle_cuda.so    "-std=c++17 --fmad=false" ;;
      mafft-fast)     build_cuda mafft-fast     mafft_cuda.cu     libmafft_cuda.so     "-std=c++17 -fmad=false" ;;
      famsa-fast)     build_cuda famsa-fast     famsa_cuda.cu     libfamsa_cuda.so     "" ;;
      plmc-cuda)      build_cuda plmc-cuda      plmc_cuda.cu      libplmc_cuda.so      "-lcublasLt -lcublas" ;;
      catapro-fast)   build_cuda catapro-fast   catapro_cuda.cu   libcatapro_cuda.so   "-lcublasLt -lcublas" ;;
      grasp-fast)     build_cuda grasp-fast     grasp_cuda.cu     libgrasp_cuda.so     "-std=c++17" ;;
      enzymm-fast)    build_cuda enzymm-fast    enzymm_cuda.cu    libenzymm_cuda.so    "" ;;
      allmetal3d-fast) build_cuda allmetal3d-fast am3d_cuda.cu    liballmetal3d_cuda.so "-std=c++17" ;;
      squidly-fast)   build_cuda squidly-fast   esm2_cuda.cu      libsquidly_cuda.so   "-std=c++17 -lcublasLt -lcublas" ;;
      mmseqs-fast|foldseek-fast|foldmason-fast)
        if [ -f "$ROOT/tools/$tool/tools/build_cuda.sh" ]; then
          echo "  tools/$tool/tools/build_cuda.sh -> $DIST_BIN"
          bash "$ROOT/tools/$tool/tools/build_cuda.sh" "$DIST_BIN"
        fi ;;
      kraken2-fast|prodigal-fast|fasttree-fast|emboss-align-fast|hmmer-fast|gemme-fast|fieldtools-fast|dssp-fast|tmalign-fast|lolalign-fast|bwamem-fast|fpocket-fast|cdhit-fast|clustalo-fast|blastp-fast|hhsuite-fast|diamond-fast|iqtree-fast|minimap2-fast|tblastn-fast|blastn-fast|jackhmmer-fast|nhmmer-fast|fimo-fast|viennarna-fast|psiblast-fast|usalign-fast|star-fast|raxml-fast|metabat2-fast|minced-fast|pilercr-fast|pear-fast|fasta3-fast|jellyfish-fast|ccmpred-fast|trnascan-fast|hbplus-fast|msms-fast|kmc-fast|dialignt-fast|blastmask-fast|tblastx-fast|windowmasker-fast|rpsblast-fast|cdbfasta-fast|makeblastdb-fast|psipred-fast|bowtie1-fast|deltablast-fast|varscan-fast|velvet-fast|idba-fast|blastfmt-fast|soapdenovo2-fast|gffread-fast|abyss-fast|cufflinks-fast|gmap-fast|canu-fast|cuffdiff-fast|sga-fast|bamtools-fast|snap-fast|hmmbuild-fast|gcta-fast|phmmer-fast)
        if [ -f "$ROOT/tools/$tool/scripts/build_cuda.sh" ]; then
          echo "  tools/$tool/scripts/build_cuda.sh -> $DIST_BIN"
          bash "$ROOT/tools/$tool/scripts/build_cuda.sh" "$DIST_BIN"
        fi ;;
    esac
  done
else
  echo "=== Built CPU binaries (CUDA .so skipped) ==="
fi

echo "Done. Installed artifacts in $DIST_BIN:"
ls -lh "$DIST_BIN"
