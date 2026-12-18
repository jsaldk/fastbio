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
CPU_ONLY=0
NO_WRAPPER=0
TOOLS=()

ALL_TOOLS=(
  muscle-fast mafft-fast famsa-fast plmc-cuda gemme-fast catapro-fast
  grasp-fast enzymm-fast ligandlift-fast allmetal3d-fast squidly-fast fieldtools-fast
  kraken2-fast prodigal-fast fasttree-fast emboss-align-fast
)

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
  grasp | grasp-fast           GrASP GATv2 binding-site predictor
  enzymm | enzymm-fast         EnzyMM 0.3.1 M-CSA 3D catalytic motif matcher
  ligandlift | ligandlift-fast BioLiP2 / LigandLift mmap + 3D Kabsch transfer
  allmetal3d | allmetal3d-fast AllMetal3D 0.7.3 + Water3D 3D CNN
  squidly | squidly-fast       Squidly 3B + reusable ESM2-3B core
  fieldtools | fieldtools-fast FieldTools MD electric field projection
  kraken2 | kraken2-fast       Kraken 2 k-mer taxonomic read classifier
  prodigal | prodigal-fast     Prodigal 2.6.3 prokaryotic gene finder
  fasttree | fasttree-fast     FastTree 2.1.8 / FastTreeMP approximate-ML trees
  emboss-align | emboss-align-fast  EMBOSS needle / water pairwise alignment
  all                          Install all 16 tools

Options:
  --prefix <DIR>     Install root (binaries go to <DIR>/bin, libs to <DIR>/lib) [default: ~/.local]
  --source           Force sparse-checkout build from source (fetches ONLY tools/<tool>/)
  --cpu-only         When building from source, skip nvcc CUDA backend
  --version <TAG>    GitHub Release tag to download [default: latest]
  --no-wrapper       Do not install short upstream alias wrappers (e.g. famsa, mafft, muscle)
  --list             Print available tool names and exit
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
    ligandlift|ligandlift-fast) echo "ligandlift-fast:ligandlift" ;;
    allmetal3d|allmetal3d-fast) echo "allmetal3d-fast:allmetal3d" ;;
    squidly|squidly-fast)       echo "squidly-fast:squidly" ;;
    fieldtools|fieldtools-fast) echo "fieldtools-fast:fieldtools" ;;
    kraken2|kraken2-fast)       echo "kraken2-fast:kraken2" ;;
    prodigal|prodigal-fast)     echo "prodigal-fast:prodigal" ;;
    fasttree|fasttree-fast)     echo "fasttree-fast:fasttree" ;;
    emboss-align|emboss|needle|water|emboss-align-fast) echo "emboss-align-fast:emboss-align" ;;
    *) echo "" ;;
  esac
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)     PREFIX="$2"; shift 2 ;;
    --prefix=*)   PREFIX="${1#--prefix=}"; shift ;;
    --source)     FROM_SOURCE=1; shift ;;
    --cpu-only)   CPU_ONLY=1; shift ;;
    --version)    VERSION="$2"; shift 2 ;;
    --version=*)  VERSION="${1#--version=}"; shift ;;
    --no-wrapper) NO_WRAPPER=1; shift ;;
    --list)       printf '%s\n' "${ALL_TOOLS[@]}"; exit 0 ;;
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
mkdir -p "$BIN_DIR" "$LIB_DIR"

AUTH_TOKEN="${GITHUB_TOKEN:-${GH_TOKEN:-}}"
OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"

TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/fastbio-install.XXXXXX")"
trap 'rm -rf "$TMPDIR"' EXIT

download_asset() {
  local tool="$1"
  local asset="${tool}-linux-x86_64.tar.gz"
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

install_from_tarball() {
  local tool="$1"
  local alias_name="$2"
  local tarball="$TMPDIR/${tool}-linux-x86_64.tar.gz"
  local stage="$TMPDIR/extract-$tool"
  mkdir -p "$stage"
  tar -xzf "$tarball" -C "$stage"

  # Install main binary + any CUDA/C shared libraries into BIN_DIR and symlink .so into LIB_DIR
  if [[ -f "$stage/bin/$tool" ]]; then
    install -m 0755 "$stage/bin/$tool" "$BIN_DIR/$tool"
  fi
  for so in "$stage"/bin/*.so "$stage"/lib/*.so; do
    [[ -f "$so" ]] || continue
    local base
    base="$(basename "$so")"
    install -m 0755 "$so" "$BIN_DIR/$base"
    ln -sfn "$BIN_DIR/$base" "$LIB_DIR/$base"
  done
  if [[ "$NO_WRAPPER" -eq 0 && -f "$stage/wrappers/$alias_name" ]]; then
    install -m 0755 "$stage/wrappers/$alias_name" "$BIN_DIR/$alias_name"
  fi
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
  if [[ "$tool" == "mafft-fast" ]]; then
    (cd "$tdir" && cargo build --release --bin mafft-rs)
    install -m 0755 "$tdir/target/release/mafft-rs" "$BIN_DIR/$tool"
  else
    (cd "$tdir" && cargo build --release)
    install -m 0755 "$tdir/target/release/$tool" "$BIN_DIR/$tool"
  fi

  for so in "$tdir"/target/release/*.so; do
    [[ -f "$so" ]] || continue
    local base
    base="$(basename "$so")"
    install -m 0755 "$so" "$BIN_DIR/$base"
    ln -sfn "$BIN_DIR/$base" "$LIB_DIR/$base"
  done

  if [[ "$NO_WRAPPER" -eq 0 && -f "$src/wrappers/$alias_name" ]]; then
    install -m 0755 "$src/wrappers/$alias_name" "$BIN_DIR/$alias_name"
  fi
  echo "  -> built & installed $tool into $BIN_DIR"
}

for req in "${TOOLS[@]}"; do
  resolved="$(resolve_tool "$req")"
  if [[ -z "$resolved" ]]; then
    echo "Error: unknown tool '$req'. Run with --list to see valid names." >&2
    exit 2
  fi
  tool="${resolved%%:*}"
  alias_name="${resolved##*:}"
  echo "==> Installing $tool (alias: $alias_name)..."

  if [[ "$FROM_SOURCE" -eq 0 && "$OS" == "linux" && "$ARCH" == "x86_64" ]]; then
    if download_asset "$tool"; then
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
