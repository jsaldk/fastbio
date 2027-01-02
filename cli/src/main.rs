use std::env;
use std::fs;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};

#[cfg(unix)]
use std::os::unix::process::CommandExt;

const VERSION: &str = env!("CARGO_PKG_VERSION");

struct BenchRow {
    backend: &'static str,
    throughput: &'static str,
    speedup: &'static str,
    parity: &'static str,
    vram: &'static str,
}

struct ToolSpec {
    name: &'static str,
    /// Executable name in target/release and dist/bin (differs from `name` for dssp-fast).
    bin: &'static str,
    alias: &'static str,
    dir: &'static str,
    cuda_so: &'static str,
    cuda_cu_file: &'static str,
    cuda_libs: &'static [&'static str],
    upstream: &'static str,
    summary: &'static str,
    peak_throughput: &'static str,
    peak_speedup: &'static str,
    exact_parity: &'static str,
    vram: &'static str,
    weights_hint: &'static str,
    cache_subdir: &'static str,
    example_cmd: &'static str,
    benchmarks: &'static [BenchRow],
}

const TOOLS: &[ToolSpec] = &[
    ToolSpec {
        name: "muscle-fast",
        bin: "muscle-fast",
        alias: "muscle",
        dir: "tools/muscle-fast",
        cuda_so: "libmuscle_cuda.so",
        cuda_cu_file: "muscle_cuda.cu",
        cuda_libs: &["-std=c++17", "--fmad=false"],
        upstream: "MUSCLE 5.3 (PPP Pair-HMM multiple sequence alignment)",
        summary: "AVX-512/AVX2 lane-batched & CUDA 13/12 warp-strip Pair-HMM + sparse ProbCons consistency MSA",
        peak_throughput: "712 seq/s H200 (hemopexin_500) | 506 seq/s (adeno)",
        peak_speedup: "150-763x GPU (1t) / 17-88x GPU (16t) / 3.5-5.9x CPU",
        exact_parity: "100% exact seqs (7/7; 5/7 MD5 bit-exact; CU13==CU12==CPU)",
        vram: "0.05-0.85 GiB",
        weights_hint: "No weights required (pure alignment engine)",
        cache_subdir: "muscle-fast",
        example_cmd: "fastbio muscle -align input.fa -output aligned.afa -threads 16",
        benchmarks: &[
            BenchRow { backend: "H200 GPU hemopexin_500", throughput: "712 seq/s (0.70s)", speedup: "763x 1t / 88.1x 16t", parity: "500/500 exact (GPU==CPU)", vram: "0.52 GiB" },
            BenchRow { backend: "H200 GPU adeno_fiber",   throughput: "506 seq/s (0.48s)", speedup: "603x 1t / 58.3x 16t", parity: "242/242 exact (GPU==CPU)", vram: "0.42 GiB" },
            BenchRow { backend: "H200 GPU long500_200",   throughput: "46 seq/s (4.35s)",  speedup: "41.7x 8t / 13.1x 32t", parity: "100% bit-exact (MD5)",    vram: "0.85 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t",      throughput: "44-45 seq/s",       speedup: "5.18-5.41x vs 16t",   parity: "100% exact (1t==32t)",     vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "mafft-fast",
        bin: "mafft-fast",
        alias: "mafft",
        dir: "tools/mafft-fast",
        cuda_so: "libmafft_cuda.so",
        cuda_cu_file: "mafft_cuda.cu",
        cuda_libs: &["-std=c++17", "-fmad=false"],
        upstream: "MAFFT 7.526 / rust-MAFFT (multiple sequence alignment)",
        summary: "AVX-512/AVX2 lane-batched & CUDA 13/12 wavefront L-INS-i/G-INS-i/FFT-NS-2 MSA",
        peak_throughput: "663k pairs/s GPU DP | 367 seq/s L-INS-i",
        peak_speedup: "55-189x GPU DP / 2.8-5.3x CPU e2e",
        exact_parity: "100% bit-exact (25/25 vs C MAFFT 7.526)",
        vram: "0.51 GiB",
        weights_hint: "No weights required (pure alignment engine)",
        cache_subdir: "mafft-fast",
        example_cmd: "fastbio mafft --localpair --maxiterate 1000 --thread 16 input.fa > aligned.fa",
        benchmarks: &[
            BenchRow { backend: "H200 GPU L-INS-i DP",     throughput: "663k pairs/s (0.044s)", speedup: "180x vs C 7.526 1t",   parity: "100% bit-exact",         vram: "0.51 GiB" },
            BenchRow { backend: "H200 GPU G-INS-i DP",     throughput: "608k pairs/s (0.048s)", speedup: "189x vs C 7.526 1t",   parity: "100% bit-exact",         vram: "0.51 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t L-INS", throughput: "367 seq/s (0.66s)",     speedup: "4.09x vs C 7.526 16t", parity: "100% bit-exact (EQ_1t)", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t FFT2",  throughput: "4,033 seq/s (0.06s)",   speedup: "5.33x vs C 7.526 16t", parity: "100% bit-exact",         vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "famsa-fast",
        bin: "famsa-fast",
        alias: "famsa",
        dir: "tools/famsa-fast",
        cuda_so: "libfamsa_cuda.so",
        cuda_cu_file: "famsa_cuda.cu",
        cuda_libs: &[],
        upstream: "FAMSA 2 (v2.5.2 multiple sequence alignment)",
        summary: "Clean-room GPU Boruvka MST + GPU wave DP + spin-barrier AVX-512/AVX2 Prim + lazy tree-op MSA",
        peak_throughput: "30,421 seq/s (100k LRR)",
        peak_speedup: "348x tree / 6.89x GPU / 4.52x CPU",
        exact_parity: "100.00% bit-exact (16/16 + 0.0 dist)",
        vram: "0.28-0.35 GiB",
        weights_hint: "No weights required (PFASUM43/31/60 and MIQS matrices are compiled in)",
        cache_subdir: "famsa-fast",
        example_cmd: "fastbio famsa -v input.fasta output.aln",
        benchmarks: &[
            BenchRow { backend: "H200 GPU CU13 (100k LRR)", throughput: "30,421 seq/s (3.29s)", speedup: "6.89x 32t / 42.1x tree",  parity: "Exact MST (0.0 diff)",     vram: "0.34 GiB" },
            BenchRow { backend: "H200 GPU CU13 (50k LRR)",  throughput: "30,972 seq/s (1.61s)", speedup: "5.76x 32t / 55.7x tree",  parity: "Exact MST (0.0 diff)",     vram: "0.28 GiB" },
            BenchRow { backend: "H200 GPU CU13 (15k 500aa)",throughput: "1,509 seq/s (9.94s)",  speedup: "3.36x 16t / 1.77x 32t",   parity: "Exact MST + GPU wave DP",  vram: "0.35 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 32t (15k)",  throughput: "29,586 seq/s (0.51s)", speedup: "4.52x 32t / 6.57x tree",  parity: "Exact MST (0.0 diff)",     vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 32t (100k)", throughput: "10,488 seq/s (9.54s)", speedup: "2.38x 32t / 2.17x tree",  parity: "Exact MST (0.0 diff)",     vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "plmc-cuda",
        bin: "plmc-cuda",
        alias: "plmc",
        dir: "tools/plmc-cuda",
        cuda_so: "libplmc_cuda.so",
        cuda_cu_file: "plmc_cuda.cu",
        cuda_libs: &["-lcublasLt", "-lcublas"],
        upstream: "PLMC (Potts-model L-BFGS coevolution)",
        summary: "Exact FP64 / 2xFP16-split FP32 direct-coupling analysis optimizer",
        peak_throughput: "2.76 MSA/s (DHFR fp32)",
        peak_speedup: "491.4x 1t / 102.5x 16t",
        exact_parity: "100.0% top-L, byte-exact .params (fp64)",
        vram: "0.5-2.0 GiB",
        weights_hint: "No weights required (self-contained Potts optimizer; takes .fasta / .a2m / .a3m)",
        cache_subdir: "plmc-cuda",
        example_cmd: "fastbio plmc -le 16.0 -lh 0.01 -m 100 -g -f DYR_ECOLI -c dhfr.ec -o dhfr.params DHFR.a2m",
        benchmarks: &[
            BenchRow { backend: "H200 GPU FP32 split",     throughput: "2.76 MSA/s (0.36s)", speedup: "491.4x 1t / 102.5x 16t", parity: "159/159 top-L",            vram: "<2 GiB" },
            BenchRow { backend: "H200 GPU FP64 DMMA (def)",throughput: "1.81 MSA/s (0.55s)", speedup: "321.1x 1t / 67.1x 16t",  parity: "ec_r=1.00000000 (exact)",  vram: "<2 GiB" },
            BenchRow { backend: "RTX 5090 FP32 / FP64",    throughput: "2.08 / 0.81 MSA/s",  speedup: "370x / 143x 1t",         parity: "159/159 top-L (exact)",    vram: "<2 GiB" },
            BenchRow { backend: "A40 CU12 FP32 / FP64",    throughput: "0.78 / 0.25 MSA/s",  speedup: "138x / 44x 1t",          parity: "159/159 top-L (exact)",    vram: "<2 GiB" },
            BenchRow { backend: "CPU Xeon AVX-512 64t",    throughput: "0.28 / 0.16 MSA/s",  speedup: "49.4x / 29.2x 1t",       parity: "159/159 top-L (exact)",    vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "gemme-fast",
        bin: "gemme-fast",
        alias: "gemme",
        dir: "tools/gemme-fast",
        cuda_so: "libgemme_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "GEMME (Global Epistatic Model for predicting Mutational Effects)",
        summary: "Zero-dep Rust + AVX-512/AVX2 column statistics with a bit-exact CUDA 13/12 backend; epistatic/independent/combined mutational effects",
        peak_throughput: "1.05M seq/s CPU (236k-seq MSA)",
        peak_speedup: "370-405x CPU / 15.8-127x GPU vs R",
        exact_parity: "GPU == CPU byte-identical; max_abs 5.0e-14 vs R",
        vram: "0.01-0.12 GiB",
        weights_hint: "No weights required (takes MSA .fasta + JET .res trace)",
        cache_subdir: "gemme-fast",
        example_cmd: "fastbio gemme aliBLAT.fasta --jet-res BLAT_jet.res -t 8",
        benchmarks: &[
            BenchRow { backend: "RTX PRO 6000 (BLAT 14.8k)",  throughput: "21.7k seq/s (0.68s)",   speedup: "15.8x vs R (CUDA init)", parity: "GPU == CPU exact", vram: "0.01 GiB" },
            BenchRow { backend: "RTX PRO 6000 (236k seq)",    throughput: "328k seq/s (0.72s)",    speedup: "127x vs R",              parity: "GPU == CPU exact", vram: "0.12 GiB" },
            BenchRow { backend: "CPU Xeon AVX-512 32t (14.8k)", throughput: "510k seq/s (0.029s)", speedup: "370x vs R",              parity: "max_abs 5.0e-14",  vram: "0.00 GiB" },
            BenchRow { backend: "CPU Xeon AVX-512 32t (236k)",  throughput: "1.05M seq/s (0.226s)", speedup: "405x vs R",             parity: "max_abs 7.1e-15",  vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "catapro-fast",
        bin: "catapro-fast",
        alias: "catapro",
        dir: "tools/catapro-fast",
        cuda_so: "libcatapro_cuda.so",
        cuda_cu_file: "catapro_cuda.cu",
        cuda_libs: &["-lcublasLt", "-lcublas"],
        upstream: "ProtT5-XL + MolT5 + MACCS-167 + CataPro",
        summary: "Enzyme kinetics (kcat, Km, kcat/Km) + standalone ProtT5-XL embeddings",
        peak_throughput: "385.5 pairs/s",
        peak_speedup: "88.4x GPU / 461-3,537x CPU",
        exact_parity: "r=1.00000000 (fp32) / 0.99999996 (fp16)",
        vram: "3.55 GB",
        weights_hint: "Export ProtT5-XL + MolT5 + CataPro models via tools/catapro-fast/tools/export_weights.py -> ~/.cache/fastbio/catapro-fast/",
        cache_subdir: "catapro-fast",
        example_cmd: "fastbio catapro predict --weights-dir ~/.cache/fastbio/catapro-fast -i pairs.csv -o preds.csv",
        benchmarks: &[
            BenchRow { backend: "H200 GPU FP16 (def)",     throughput: "385.5 pairs/s", speedup: "88.4x GPU / 461-3,537x CPU", parity: "r=0.99999996 (4.19e-4)", vram: "3.55 GB" },
            BenchRow { backend: "H200 GPU FP16 0-cache",   throughput: "304.6 pairs/s", speedup: "69.9x GPU / 364-2,794x CPU", parity: "r=0.99999946 (1.18e-3)", vram: "3.55 GB" },
            BenchRow { backend: "A40 GPU CU12 FP16",       throughput: "82.2 pairs/s",  speedup: "42.0x A40 / 98-754x CPU",    parity: "r=0.99999998 (2.70e-4)", vram: "2.95 GB" },
            BenchRow { backend: "CPU Xeon AMX-BF16 32t",   throughput: "6.1 pairs/s",   speedup: "1.8x H200 / 7.3-56x CPU",    parity: "r=0.99999938 (8.42e-4)", vram: "0.00 GB" },
            BenchRow { backend: "H200 ProtT5-XL embed",    throughput: "214.6 seq/s",   speedup: "6.3-8.3x HF bs=1",           parity: "min_cos=0.99999998",     vram: "3.55 GB" },
        ],
    },
    ToolSpec {
        name: "grasp-fast",
        bin: "grasp-fast",
        alias: "grasp",
        dir: "tools/grasp-fast",
        cuda_so: "libgrasp_cuda.so",
        cuda_cu_file: "grasp_cuda.cu",
        cuda_libs: &["-std=c++17"],
        upstream: "GrASP (GATv2 protein binding-site predictor)",
        summary: "Native PDB/mmCIF featurizer + GATv2 pocket predictor (CPU AVX-512 + CUDA)",
        peak_throughput: "701.1 graphs/s | 7.96 pdb/s",
        peak_speedup: "140.3x e2e / 391.7x GPU GNN",
        exact_parity: "r=1.00000000 (<2.3e-6 GNN, 5/5)",
        vram: "0.11 GiB",
        weights_hint: "Export upstream GrASP epoch_49 via tools/grasp-fast/tools/export_weights.py -> ~/.cache/fastbio/grasp-fast/grasp_full_cv0.grsp",
        cache_subdir: "grasp-fast",
        example_cmd: "fastbio grasp predict structures/ -o ./out --device auto",
        benchmarks: &[
            BenchRow { backend: "RTX 5090 GPU GNN steady",  throughput: "701.1 graphs/s",      speedup: "391.7x GNN infer",       parity: "r=1.00000000 (<=2.21e-6)", vram: "0.11 GiB" },
            BenchRow { backend: "RTX 5090 GPU e2e (5 PDB)", throughput: "7.96 struct/s (0.63s)",speedup: "140.3x upstream e2e",   parity: "5/5 pockets (r=0.985)",    vram: "0.11 GiB" },
            BenchRow { backend: "CPU AVX-512 4t e2e",       throughput: "4.58 struct/s (1.09s)",speedup: "80.7x upstream e2e",    parity: "r=1.00000000 (<=2.33e-6)", vram: "0.00 GiB" },
            BenchRow { backend: "CPU AVX-512 1t e2e",       throughput: "4.11 struct/s (1.22s)",speedup: "72.3x upstream e2e",    parity: "r=1.00000000 (<=2.33e-6)", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "enzymm-fast",
        bin: "enzymm-fast",
        alias: "enzymm",
        dir: "tools/enzymm-fast",
        cuda_so: "libenzymm_cuda.so",
        cuda_cu_file: "enzymm_cuda.cu",
        cuda_libs: &[],
        upstream: "EnzyMM 0.3.1 (M-CSA 3D catalytic motifs)",
        summary: "Bit-exact 3D geometric M-CSA catalytic site motif matcher",
        peak_throughput: "276 struct/s (1.87M q/s)",
        peak_speedup: "655.6x 1t / 44.9x 64t",
        exact_parity: "411/411 (0.000000 A/logE/deg)",
        vram: "1.56-3.64 GiB",
        weights_hint: "Pack upstream M-CSA Jess templates via: fastbio enzymm --build-pack ~/.cache/fastbio/enzymm-fast/mcsa_templates.ezm -t <templates_dir>",
        cache_subdir: "enzymm-fast",
        example_cmd: "fastbio enzymm -i structure.pdb -o matches.tsv",
        benchmarks: &[
            BenchRow { backend: "H200 GPU CU13 (825 str)", throughput: "276 struct/s",  speedup: "655.6x 1t / 44.9x 64t", parity: "2,055/2,055 (bit-exact)", vram: "3.64 GiB" },
            BenchRow { backend: "H200 GPU CU13 (165 str)", throughput: "251 struct/s",  speedup: "596.0x 1t / 40.8x 64t", parity: "411/411 (0.000000 A)",    vram: "1.56 GiB" },
            BenchRow { backend: "A40 GPU CU12 (165 str)",  throughput: "164 struct/s",  speedup: "389.3x 1t / 26.7x 64t", parity: "411/411 (bit-exact)",     vram: "-" },
            BenchRow { backend: "CPU EPYC AVX2 64t",       throughput: "126 struct/s",  speedup: "299.7x 1t / 20.5x 64t", parity: "411/411 (bit-exact)",     vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 1t",        throughput: "9.7 struct/s",  speedup: "23.1x 1t / 1.58x 64t",  parity: "411/411 (bit-exact)",     vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "allmetal3d-fast",
        bin: "allmetal3d-fast",
        alias: "allmetal3d",
        dir: "tools/allmetal3d-fast",
        cuda_so: "liballmetal3d_cuda.so",
        cuda_cu_file: "am3d_cuda.cu",
        cuda_libs: &["-std=c++17"],
        upstream: "AllMetal3D 0.7.3 + Water3D (3D CNN metal site predictor)",
        summary: "Native 8-ch 32^3 voxelizer + 64^3 radix-2 FFT 3D CNN (zero cuFFT)",
        peak_throughput: "30.1 boxes/s | 0.41 pdb/s",
        peak_speedup: "13.9x GPU e2e / 56.6x CPU",
        exact_parity: "r=1.0000000 (<2.4e-6 vox, 0.000 A)",
        vram: "2.41 GiB",
        weights_hint: "Export upstream AllMetal3D weights via tools/allmetal3d-fast/tools/export_weights.py -> ~/.cache/fastbio/allmetal3d-fast/",
        cache_subdir: "allmetal3d-fast",
        example_cmd: "fastbio allmetal3d predict protein.pdb -o ./out --device auto",
        benchmarks: &[
            BenchRow { backend: "RTX 5090 GPU FP32 (246b)", throughput: "30.1 boxes/s (12.1s)", speedup: "13.9x upstream e2e",    parity: "r>=0.99999985 (100% ID)",  vram: "2.41 GiB" },
            BenchRow { backend: "CPU AVX-512 8t FP32",      throughput: "1.19 boxes/s",         speedup: "56.6x PyTorch CPU",     parity: "r=1.0000000 (2.24e-7)",    vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "squidly-fast",
        bin: "squidly-fast",
        alias: "squidly",
        dir: "tools/squidly-fast",
        cuda_so: "libsquidly_cuda.so",
        cuda_cu_file: "esm2_cuda.cu",
        cuda_libs: &["-std=c++17", "-lcublasLt", "-lcublas"],
        upstream: "Squidly 3B + ESM2-3B (catalytic residue ensemble)",
        summary: "Reusable ESM2-3B RoPE engine (--embed-only) + 5x Contrastive/BiLSTM heads",
        peak_throughput: "20,190 res/s ESM2 | 431 res/s e2e",
        peak_speedup: "~53x e2e / 4.1x lower VRAM",
        exact_parity: "r=0.99999985 (fp16) | 4/4 exact",
        vram: "6.16 GiB",
        weights_hint: "Export ESM2-3B + Squidly 3B heads via tools/squidly-fast/tools/export_weights.py -> ~/.cache/fastbio/squidly-fast/",
        cache_subdir: "squidly-fast",
        example_cmd: "fastbio squidly -i enzymes.fasta -o preds.tsv --device auto",
        benchmarks: &[
            BenchRow { backend: "RTX 5090 ESM2-3B FP16",    throughput: "20,190 res/s (52.4/s)",speedup: "sm_120 native",          parity: "r=0.99999985 (4/4 exact)", vram: "6.16 GiB" },
            BenchRow { backend: "RTX 5090 e2e (1t heads)",  throughput: "431.3 res/s (1.12/s)", speedup: "~53x upstream A40",      parity: "r=0.99999985 (1.22e-3)",   vram: "6.16 GiB" },
            BenchRow { backend: "RTX 5090 ESM2-3B FP32",    throughput: "strict FP32 path",     speedup: "4.1x lower VRAM",        parity: "r=0.99999992 (8.1e-4)",    vram: "6.16 GiB" },
        ],
    },
    ToolSpec {
        name: "fieldtools-fast",
        bin: "fieldtools-fast",
        alias: "fieldtools",
        dir: "tools/fieldtools-fast",
        cuda_so: "libfieldtools_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "FieldTools (electric fields from MD trajectories)",
        summary: "Zero-dep Rust + AVX-512/AVX2 electric field / energy calculator with a bit-exact CUDA 13/12 backend for Amber/DCD/PDB trajectories",
        peak_throughput: "7,140 frames/s CPU (43.6k atoms)",
        peak_speedup: "198-3033x CPU / 5.8-360x GPU vs Python",
        exact_parity: "GPU == CPU byte-identical; max_abs 3.2e-12 vs Python (TIP4P FP64)",
        vram: "0.04-0.50 GiB",
        weights_hint: "No weights required (takes Amber .nc/.dcd + .parm7/.prmtop or .pdb/.pqr)",
        cache_subdir: "fieldtools-fast",
        example_cmd: "fastbio fieldtools -nc KPC.nc -parm KPC.parm7 -target field_target.dat -exclude_atoms exclude_mask.dat -out KPC_field.pkl",
        benchmarks: &[
            BenchRow { backend: "RTX PRO 6000 (KPC 10f)",     throughput: "11 frames/s (0.88s)",   speedup: "5.8x vs Python (CUDA init)", parity: "GPU == CPU exact", vram: "0.04 GiB" },
            BenchRow { backend: "RTX PRO 6000 (KPC 1000f)",   throughput: "847 frames/s (1.18s)",  speedup: "360x vs Python",             parity: "GPU == CPU exact", vram: "0.50 GiB" },
            BenchRow { backend: "CPU Xeon AVX-512 32t (10f)",   throughput: "385 frames/s (0.026s)",  speedup: "198x vs Python",  parity: "max_abs 3.2e-12 (TIP4P)", vram: "0.00 GiB" },
            BenchRow { backend: "CPU Xeon AVX-512 32t (1000f)", throughput: "7,140 frames/s (0.14s)", speedup: "3033x vs Python", parity: "1t == 32t exact",          vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "kraken2-fast",
        bin: "kraken2-fast",
        alias: "kraken2",
        dir: "tools/kraken2-fast",
        cuda_so: "libkraken2fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Kraken 2 (2.0.9-beta classifier; k-mer taxonomic classification of reads)",
        summary: "AVX2 + CUDA 13/12 minimizer lookup and LCA classification, byte-identical output",
        peak_throughput: "14.7 M reads/s CPU (32t) | 11.2 M reads/s GPU (16t)",
        peak_speedup: "3.7-8.8x GPU wall / 3.9-11.1x CPU wall",
        exact_parity: "byte-identical output files (all measured runs)",
        vram: "1.1-8.3 GiB (whole hash table on the GPU)",
        weights_hint: "Needs a Kraken 2 database (for example the public Standard-8 index); none is bundled",
        cache_subdir: "kraken2-fast",
        example_cmd: "fastbio kraken2 --db k2db --threads 16 --report s.kreport --output s.kraken reads.fq.gz",
        benchmarks: &[
            BenchRow { backend: "RTX A5000 Standard-8 16M reads 4t", throughput: "6.82 M reads/s", speedup: "8.6x wall / 12.8x classify", parity: "byte-identical", vram: "8.3 GiB" },
            BenchRow { backend: "RTX A5000 Standard-8 4M reads 16t", throughput: "11.24 M reads/s (2.00 s)", speedup: "4.1x wall / 8.6x classify", parity: "byte-identical", vram: "8.3 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 4M reads 1t", throughput: "0.57 M reads/s (7.41 s)", speedup: "3.9x wall", parity: "byte-identical", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 4M reads 32t", throughput: "14.71 M reads/s (0.62 s)", speedup: "11.1x wall", parity: "byte-identical", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "prodigal-fast",
        bin: "prodigal-fast",
        alias: "prodigal",
        dir: "tools/prodigal-fast",
        cuda_so: "libprodigal_fast_cuda13.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Prodigal v2.6.3 (prokaryotic gene finding)",
        summary: "AVX2/AVX-512 dynamic programming, multithreaded contigs, optional CUDA 13/12 metagenome scoring",
        peak_throughput: "98.3 Mbp/s CPU (64t) | 679 Mbp metagenome in 6.9 s",
        peak_speedup: "6-46x single / 25-701x meta CPU / 146-302x meta GPU",
        exact_parity: "identical gbk, faa and fna (cmp, all measured runs)",
        vram: "1.7-2.2 GiB (meta mode)",
        weights_hint: "No weights required (training is computed per genome)",
        cache_subdir: "prodigal-fast",
        example_cmd: "fastbio prodigal -p meta -i contigs.fna -f gff -o genes.gff -a proteins.faa -q",
        benchmarks: &[
            BenchRow { backend: "RTX A5000 meta mfd200 16t", throughput: "679 Mbp in 19.37 s", speedup: "302x", parity: "md5 = upstream", vram: "2.2 GiB" },
            BenchRow { backend: "RTX A5000 meta mfd20 16t", throughput: "43.8 Mbp in 1.92 s", speedup: "205x", parity: "identical", vram: "1.7 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 single S. violaceusniger 64t", throughput: "5.2 Mbp/s (2.05 s)", speedup: "46x", parity: "identical", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 meta mfd200 64t", throughput: "98.3 Mbp/s (6.91 s)", speedup: "701x", parity: "md5 = upstream", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "fasttree-fast",
        bin: "fasttree-fast",
        alias: "fasttree",
        dir: "tools/fasttree-fast",
        cuda_so: "libfasttree_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "FastTree 2.1.8 / FastTreeMP (approximately-maximum-likelihood trees)",
        summary: "AVX2/AVX-512 SIMD, deterministic multithreading and CUDA 13/12 top-hits scan; serial-FastTree trees at every thread count",
        peak_throughput: "43,934 x 755 protein tree in 12.0 min (16t)",
        peak_speedup: "1.7-2.1x 1t / 2.5-4.1x 16t CPU / 3.2x GPU",
        exact_parity: "same trees, support values, likelihoods and logs as double-precision FastTree",
        vram: "0.28-0.69 GiB",
        weights_hint: "No weights required",
        cache_subdir: "fasttree-fast",
        example_cmd: "fastbio fasttree -lg -gamma alignment.fa > tree.nwk",
        benchmarks: &[
            BenchRow { backend: "RTX A5000 14608 x 860 protein 16t", throughput: "455 s", speedup: "3.16x vs FastTreeMP-16", parity: "identical tree", vram: "0.28 GiB" },
            BenchRow { backend: "CPU 380 x 1887 protein 16t", throughput: "10.2 s", speedup: "4.05x vs FastTreeMP-16", parity: "identical tree", vram: "0.00 GiB" },
            BenchRow { backend: "CPU 14608 x 860 protein 1t", throughput: "12.5 min", speedup: "1.90x vs FastTree", parity: "identical tree", vram: "0.00 GiB" },
            BenchRow { backend: "CPU 43934 x 755 protein 16t", throughput: "12.0 min", speedup: "2.46x vs FastTreeMP-16", parity: "identical tree", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "emboss-align-fast",
        bin: "emboss-align-fast",
        alias: "emboss-align",
        dir: "tools/emboss-align-fast",
        cuda_so: "libemboss_align_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "EMBOSS 6.6.0.0 needle (Needleman-Wunsch) and water (Smith-Waterman)",
        summary: "16-bit AVX2/AVX-512 striped DP, multithreaded and CUDA 13/12 batched alignment with EMBOSS-identical reports",
        peak_throughput: "113 GCUPS (water, GPU kernel)",
        peak_speedup: "15-36x 1t / 52-300x 16t CPU / 37-157x GPU",
        exact_parity: "byte-identical reports (modulo Rundate and output-file name)",
        vram: "1.6-4.3 GiB",
        weights_hint: "No weights required (EMBOSS matrices are bundled)",
        cache_subdir: "emboss-align-fast",
        example_cmd: "fastbio emboss-align needle -asequence a.fa -bsequence db.fa -gapopen 10 -gapextend 0.5 -outfile out.needle",
        benchmarks: &[
            BenchRow { backend: "RTX A5000 water 1 x 27,546", throughput: "0.77 s (111-113 GCUPS)", speedup: "157x", parity: "byte-identical", vram: "4.0 GiB" },
            BenchRow { backend: "RTX A5000 needle 1 x 27,546", throughput: "1.57 s (74-80 GCUPS)", speedup: "65x", parity: "byte-identical", vram: "4.3 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 water 1 x 27,546 1t", throughput: "3.68 s", speedup: "35x", parity: "byte-identical", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 water 1 x 27,546 16t", throughput: "0.43 s", speedup: "300x", parity: "byte-identical", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "hmmer-fast",
        bin: "hmmer-fast",
        alias: "hmmer",
        dir: "tools/hmmer-fast",
        cuda_so: "libhmmer_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "HMMER 3.4 (hmmsearch, hmmscan, hmmpress profile HMM search)",
        summary: "v0.3.0: AVX-512/AVX2 2-way batched filters + native VEX Fwd/Bck/OptAcc + warp-cooperative CUDA 13/12 cascade & region stochastic trace",
        peak_throughput: "8.48 M comparisons/s GPU hmmscan (3.70 M/s L40 hmmsearch)",
        peak_speedup: "23.8-39x hmmsearch / 88-162x hmmscan",
        exact_parity: "15/15 files identical + 34/34 BioTools gates PASS (CUDA 13 == CUDA 12 == CPU, 0 differing lines)",
        vram: "0.25-0.90 GiB",
        weights_hint: "No weights required; bring your own HMM database (for example Pfam-A)",
        cache_subdir: "hmmer-fast",
        example_cmd: "fastbio hmmer hmmsearch --cpu 16 --tblout hits.tbl -E 1e-5 Pfam-A.hmm proteins.fa > hits.out",
        benchmarks: &[
            BenchRow { backend: "L40 GPU hmmscan 16t (CU13/12)", throughput: "5.50 s / 4.32 s", speedup: "~143-183x", parity: "CU13 == CU12 == CPU exact", vram: "0.47 GiB" },
            BenchRow { backend: "L40 GPU hmmsearch 16t", throughput: "31.14 s", speedup: "~39x (1.70x vs v0.2)", parity: "CU13 == CU12 == CPU exact", vram: "0.90 GiB" },
            BenchRow { backend: "RTX A5000 hmmscan 16t", throughput: "8.17 s", speedup: "88.1x (1.58x vs v0.2)", parity: "CU13 == CU12 == CPU exact", vram: "0.25 GiB" },
            BenchRow { backend: "RTX A5000 hmmsearch 16t", throughput: "53.39 s", speedup: "23.8x (1.50x vs v0.2)", parity: "CU13 == CU12 == CPU exact", vram: "0.52 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 hmmscan 16t", throughput: "4.87 s", speedup: "162x (1.35x vs v0.2)", parity: "15/15 identical", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 hmmsearch 16t", throughput: "47.29 s", speedup: "25.7x (1.76x vs v0.2)", parity: "15/15 identical", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "dssp-fast",
        bin: "mkdssp-fast",
        alias: "dssp",
        dir: "tools/dssp-fast",
        cuda_so: "libdssp_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "DSSP 2.0.4 (mkdssp protein secondary structure assignment)",
        summary: "Byte-identical mkdssp 2.0.4: batch mode, AVX-512/AVX2 accessibility and CUDA 13/12 H-bond energies + accessibility",
        peak_throughput: "849 structures/s (RTX A5000, 16 thr)",
        peak_speedup: "40-49x GPU / 16-27x CPU (vs one mkdssp per file)",
        exact_parity: "1,346/1,346 DSSP files byte-identical (ss8, H-bonds, ACC)",
        vram: "0.27-0.52 GiB",
        weights_hint: "No weights required (pure geometry)",
        cache_subdir: "dssp-fast",
        example_cmd: "fastbio dssp -i structures/ -o dssp_out/ --threads 16",
        benchmarks: &[
            BenchRow { backend: "RTX A5000 1,393 PDB 16t", throughput: "849 files/s (1.64s)", speedup: "48.8x", parity: "byte-identical", vram: "0.29 GiB" },
            BenchRow { backend: "L40 1,393 PDB 16t", throughput: "722 files/s (1.93s)", speedup: "43.7x", parity: "byte-identical", vram: "0.52 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (1,393)", throughput: "435 files/s (3.20s)", speedup: "26.3x", parity: "byte-identical", vram: "0.00 GiB" },
            BenchRow { backend: "CPU Xeon AVX2 16t (1,393)", throughput: "284 files/s (4.90s)", speedup: "16.3x", parity: "byte-identical", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 1t (1,393)", throughput: "37 files/s (38.05s)", speedup: "2.2x", parity: "byte-identical", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "tmalign-fast",
        bin: "tmalign-fast",
        alias: "tmalign",
        dir: "tools/tmalign-fast",
        cuda_so: "libtmalign_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "TM-align 20190822 (TM-score protein structure alignment)",
        summary: "Byte-identical TMalign: same CLI and report, -dir/-dir2 batch modes on all cores (AVX-512/AVX2) or one warp per pair on CUDA 13/12",
        peak_throughput: "638 pairs/s 1v1000 / 478 pairs/s all-vs-all (EPYC, 128 thr)",
        peak_speedup: "134-137x CPU (128 thr) / 24-31x GPU (FP64-bound A5000) vs serial TMalign",
        exact_parity: "4,950/4,950 all-vs-all + 1,000/1,000 one-vs-many reports byte-identical (CPU, CUDA 13, CUDA 12)",
        vram: "0.40-0.46 GiB",
        weights_hint: "No weights required (pure geometry)",
        cache_subdir: "tmalign-fast",
        example_cmd: "fastbio tmalign -dir structures/ list.txt --threads 64 > tmalign.out",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 128t ava 4,950", throughput: "478 pairs/s (10.37s)", speedup: "136.6x", parity: "byte-identical", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 128t 1v1000", throughput: "638 pairs/s (1.57s)", speedup: "134.4x", parity: "byte-identical", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t ava 4,950", throughput: "132 pairs/s (37.59s)", speedup: "37.7x", parity: "byte-identical", vram: "0.00 GiB" },
            BenchRow { backend: "RTX A5000 CUDA 13 ava 4,950", throughput: "109 pairs/s (45.29s)", speedup: "31.3x", parity: "byte-identical", vram: "0.40 GiB" },
            BenchRow { backend: "RTX A5000 CUDA 13 1v1000", throughput: "114 pairs/s (8.74s)", speedup: "24.1x", parity: "byte-identical", vram: "0.46 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 1t ava 4,950", throughput: "8.5 pairs/s (580.5s)", speedup: "2.4x", parity: "byte-identical", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "lolalign-fast",
        bin: "lolalign-fast",
        alias: "lolalign",
        dir: "tools/lolalign-fast",
        cuda_so: "liblolalign_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "LoL-align (Foldseek --alignment-type 3, probabilistic local structure alignment)",
        summary: "Row-identical Foldseek LoL-align: easy-search CLI and 12-column m8, exhaustive all-vs-all on AVX-512/AVX2 or one warp per pair on CUDA 13/12",
        peak_throughput: "1,502 pairs/s GPU (A5000) / 736 pairs/s CPU (EPYC, 16 thr)",
        peak_speedup: "1.2-2.6x CPU (16 thr) / 1.7-2.7x GPU vs Foldseek 16 thr",
        exact_parity: "250,000/250,000 + 40,000/40,000 + 900/900 rows identical to Foldseek (CPU, CUDA 13, CUDA 12)",
        vram: "1.3-14.0 GiB (adapts to free memory, max 60%)",
        weights_hint: "No weights required (model parameters compiled in)",
        cache_subdir: "lolalign-fast",
        example_cmd: "fastbio lolalign easy-search q.pdb targets/ res.m8 tmp --alignment-type 3 --exhaustive-search 1 -e inf",
        benchmarks: &[
            BenchRow { backend: "RTX A5000 CUDA 13 afdb500 250,000", throughput: "1,502 pairs/s (166.46s)", speedup: "2.70x", parity: "row-identical", vram: "14.01 GiB" },
            BenchRow { backend: "RTX A5000 CUDA 13 afdb200 40,000", throughput: "1,184 pairs/s (33.79s)", speedup: "2.19x", parity: "row-identical", vram: "13.98 GiB" },
            BenchRow { backend: "L4 CUDA 13 afdb200 40,000", throughput: "940 pairs/s (42.56s)", speedup: "1.74x", parity: "row-identical", vram: "13.14 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t afdb500 250,000", throughput: "689 pairs/s (363.12s)", speedup: "1.24x", parity: "row-identical", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t afdb200 40,000", throughput: "736 pairs/s (54.32s)", speedup: "1.36x", parity: "row-identical", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 1t 3x200", throughput: "37.2 pairs/s (16.15s)", speedup: "1.17x", parity: "row-identical", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "bwamem-fast",
        bin: "bwamem-fast",
        alias: "bwamem",
        dir: "tools/bwamem-fast",
        cuda_so: "libbwamemfast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "BWA-MEM 0.7.17 (bwa mem / bwa index short-read mapper)",
        summary: "Byte-identical BWA-MEM: same SAM records and index files as bwa 0.7.17, coroutine-interleaved FM-index seeding with AVX2/AVX-512BW extension and optional CUDA 13/12 seeding",
        peak_throughput: "82.4k reads/s CPU (EPYC, 24 thr) / 50.6k reads/s GPU (A5000 + 16 thr)",
        peak_speedup: "2.5-2.7x CPU (24 thr) / 2.2-2.3x GPU vs bwa mem same threads",
        exact_parity: "499,979/499,979 SE + 999,958/999,958 PE SAM records identical to bwa mem (CPU, CUDA 13, CUDA 12)",
        vram: "8.0 GiB (GRCh38)",
        weights_hint: "No weights required (uses standard BWA index files)",
        cache_subdir: "bwamem-fast",
        example_cmd: "fastbio bwamem mem -t 16 ref.fa r1.fq.gz r2.fq.gz > out.sam",
        benchmarks: &[
            BenchRow { backend: "RTX A5000 CUDA 13 GRCh38 500k SE 16t", throughput: "51.9k reads/s (9.63s)", speedup: "2.19x", parity: "byte-identical", vram: "8.01 GiB" },
            BenchRow { backend: "RTX A5000 CUDA 13 GRCh38 500k PE 16t", throughput: "50.6k reads/s (19.78s)", speedup: "2.26x", parity: "byte-identical", vram: "8.04 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 24t GRCh38 500k SE", throughput: "81.0k reads/s (6.17s)", speedup: "2.70x", parity: "byte-identical", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 24t GRCh38 500k PE", throughput: "82.4k reads/s (12.13s)", speedup: "2.47x", parity: "byte-identical", vram: "0.00 GiB" },
            BenchRow { backend: "CPU Xeon AVX2 16t GRCh38 500k PE", throughput: "32.8k reads/s (30.51s)", speedup: "1.46x", parity: "byte-identical", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "jet2-fast",
        bin: "jet2-fast",
        alias: "jet2",
        dir: "tools/jet2-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "JET2 (Joint Evolutionary Trees 2 interface prediction)",
        summary: "Clean-room Rust JET2 with parallel tree trace, CV/PC/Tjet scoring, and opt-in CUDA sampled pair kernel",
        peak_throughput: "292ms/protein on 16t CPU",
        peak_speedup: "15-93x CPU vs Java JET2",
        exact_parity: "Bitwise exact trace & interface scores on 6/6 real MSAs",
        vram: "0.00 GiB (CPU default)",
        weights_hint: "No weights required",
        cache_subdir: "jet2-fast",
        example_cmd: "fastbio jet2 -i input.pdb -m input.a3m -o out/",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t", throughput: "292 ms/protein", speedup: "15-93x", parity: "bitwise exact", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "fpocket-fast",
        bin: "fpocket-fast",
        alias: "fpocket",
        dir: "tools/fpocket-fast",
        cuda_so: "libfpocketfast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "fpocket 4.0 (Voronoi alpha-sphere pocket detection)",
        summary: "Zero-Qhull native Rust + CUDA 13/12 fpocket 4.0 drop-in with exact pocket ranking and druggability scores",
        peak_throughput: "113 PDBs/s CPU (16t) / 46 PDBs/s GPU (H200)",
        peak_speedup: "14.4-395x CPU / 132x GPU vs fpocket 4.0",
        exact_parity: "150/150 top pockets & 4,828/4,828 scores exact vs fpocket 4.0",
        vram: "0.58 GiB (GPU) / 0.00 GiB (CPU)",
        weights_hint: "No weights required",
        cache_subdir: "fpocket-fast",
        example_cmd: "fastbio fpocket -f protein.pdb",
        benchmarks: &[
            BenchRow { backend: "H200 CUDA 13 (150-PDB cohort)", throughput: "3.23s (150 PDBs)", speedup: "132x", parity: "150/150 exact", vram: "0.58 GiB" },
            BenchRow { backend: "CPU 16t (150-PDB cohort)", throughput: "1.33s (150 PDBs)", speedup: "395x", parity: "150/150 exact", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "cdhit-fast",
        bin: "cdhit-fast",
        alias: "cdhit",
        dir: "tools/cdhit-fast",
        cuda_so: "libcdhitfast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "CD-HIT 4.8.1 (cd-hit / cd-hit-est / cd-hit-2d / cd-hit-est-2d)",
        summary: "Byte-identical CD-HIT 4.8.1 in Rust + AVX-512/AVX2 + CUDA 13/12 across all 4 clustering modes",
        peak_throughput: "1.82s (sp100k c90, 32t CPU) / 2.72s (L40 GPU)",
        peak_speedup: "4.2x geomean CPU (up to 19.1x) / 7.6x geomean GPU (up to 100.8x vs 1t)",
        exact_parity: "12/12 + 18/18 byte-identical .fa & .clstr (CPU == CU13 == CU12 == upstream)",
        vram: "4.5 GiB (sp100k) / 0.00 GiB (CPU)",
        weights_hint: "No weights required",
        cache_subdir: "cdhit-fast",
        example_cmd: "fastbio cdhit -i seqs.faa -o nr90.faa -c 0.9 -T 16",
        benchmarks: &[
            BenchRow { backend: "L40 CUDA 13 (sp100k c90 g1)", throughput: "2.72s", speedup: "7.6x geomean", parity: "byte-identical", vram: "4.50 GiB" },
            BenchRow { backend: "CPU AVX-512/AVX2 32t (sp100k c90)", throughput: "1.82s", speedup: "4.2x geomean (19.1x c90)", parity: "byte-identical", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "clustalo-fast",
        bin: "clustalo-fast",
        alias: "clustalo",
        dir: "tools/clustalo-fast",
        cuda_so: "libclustalofast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Clustal Omega 1.2.4 (scalable protein MSA)",
        summary: "Bit-exact, deterministic Clustal Omega 1.2.4 in Rust + AVX2/AVX-512 + CUDA 13/12",
        peak_throughput: "15.5s (long5000, 16t CPU) / 5.60s (long1000, GPU)",
        peak_speedup: "10.2-28.3x CPU (16t) / 4.6-15.2x GPU vs Clustal Omega 1.2.4",
        exact_parity: "7/7 MD5 bit-exact & deterministic (1t == 16t == CU13 == CU12)",
        vram: "0.02 GiB (GPU) / 0.00 GiB (CPU)",
        weights_hint: "No weights required",
        cache_subdir: "clustalo-fast",
        example_cmd: "fastbio clustalo -i seqs.fa -o aligned.fa --threads 16",
        benchmarks: &[
            BenchRow { backend: "RTX 3070 Ti CUDA 13 (long1000)", throughput: "5.60s", speedup: "15.2x", parity: "MD5 bit-exact", vram: "0.02 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (long5000)", throughput: "15.5s", speedup: "28.3x", parity: "MD5 bit-exact", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "trimal-fast",
        bin: "trimal-fast",
        alias: "trimal",
        dir: "tools/trimal-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "trimAl 1.4.rev15 (automated MSA trimming)",
        summary: "Byte-identical trimAl 1.4.rev15 in Rust + C AVX-512/AVX2 SIMD across all trimming modes and 12 formats",
        peak_throughput: "0.038s (long1000 -automated1) / 0.113s (hemo4188)",
        peak_speedup: "17-411x CPU (105-170x -automated1, 363-411x overlap)",
        exact_parity: "100% MD5 byte-identical across all modes & 12 output formats",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "trimal-fast",
        example_cmd: "fastbio trimal -in msa.fa -out trimmed.fa -automated1",
        benchmarks: &[
            BenchRow { backend: "CPU AVX-512/AVX2 16t (hemo4188 -automated1)", throughput: "0.113s (vs 16.08s)", speedup: "142x", parity: "MD5 byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU AVX-512/AVX2 16t (long1000 -automated1)", throughput: "0.038s (vs 6.52s)", speedup: "170x", parity: "MD5 byte-exact", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "propka-fast",
        bin: "propka-fast",
        alias: "propka",
        dir: "tools/propka-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "PROPKA 3.5.1 (empirical protein & ligand pKa prediction)",
        summary: "Zero-Python native Rust PROPKA 3.5.1 with spatial cell lists, SoA desolvation, and multi-threaded batch mode",
        peak_throughput: "0.027s (1brs cold 1t) / 0.070s (100 PDBs 16t)",
        peak_speedup: "29.5-101x single cold CLI / 90-956x batched CPU",
        exact_parity: "10/10 wwPDB .pka files 100% byte-exact (0.000 max |dpKa|, 744 groups)",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "propka-fast",
        example_cmd: "fastbio propka -q --threads 8 --out-dir pka_out/ 1UBQ.pdb",
        benchmarks: &[
            BenchRow { backend: "CPU 1t cold (1brs-crystal, 184 groups)", throughput: "0.027s (vs 2.775s)", speedup: "101.0x", parity: "byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU 16t batch (100 PDBs, 7,440 groups)", throughput: "0.070s (vs 66.51s)", speedup: "956.3x", parity: "byte-exact", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "freesasa-fast",
        bin: "freesasa-fast",
        alias: "freesasa",
        dir: "tools/freesasa-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "FreeSASA 2.2.1 (Lee-Richards & Shrake-Rupley SASA)",
        summary: "Zero-dependency Rust + C11 AVX-512/AVX2 SASA engine with ProtOr/NACCESS/OONS classifiers, C ABI, and batch mode",
        peak_throughput: "2.68ms (1brs LR, 16t) / 0.103s (100 PDBs LR, 16t)",
        peak_speedup: "6.0-6.4x matched (1-16t) / 64.2x LR & 44.1x SR vs 1t",
        exact_parity: "10/10 wwPDB exact (LR <=4.7e-8 rel, SR <=8.8e-11 rel, 0/1.75M flips)",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "freesasa-fast",
        example_cmd: "fastbio freesasa -L -t 16 protein.pdb",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (100 PDBs LR n=20)", throughput: "0.103s (vs 0.658s 16w / 6.594s 1t)", speedup: "6.4x (64.2x vs 1t)", parity: "rel <= 4.7e-8", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (100 PDBs SR n=100)", throughput: "0.036s (vs 0.204s 16w / 1.572s 1t)", speedup: "5.7x (44.1x vs 1t)", parity: "rel <= 8.8e-11", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "bedtools-fast",
        bin: "bedtools-fast",
        alias: "bedtools",
        dir: "tools/bedtools-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "BEDTools v2.31.1 (genomic interval arithmetic)",
        summary: "Zero-copy Rust + C SIMD (AVX-512/AVX2) BEDTools v2.31.1 drop-in across 13 subcommands with .gz & stdin support",
        peak_throughput: "0.039s (getfasta 200k) / 0.080s (genomecov 1M) / 0.124s (intersect 1M x 1M)",
        peak_speedup: "7.4-97.8x CPU across 16 1M-interval benchmarks (0 subcommands <7x)",
        exact_parity: "69/69 + 16/16 1M-interval exact MD5 parity vs BEDTools v2.31.1",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "bedtools-fast",
        example_cmd: "fastbio bedtools intersect -sorted -wo -a a.bed -b b.bed",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (getfasta -s 200k/50Mbp)", throughput: "0.039s (vs 3.812s)", speedup: "97.8x", parity: "exact MD5", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (genomecov -bg 1M)", throughput: "0.080s (vs 6.551s)", speedup: "81.8x", parity: "exact MD5", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (coverage 1M x 1M)", throughput: "0.135s (vs 5.378s)", speedup: "39.9x", parity: "exact MD5", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 8t (intersect -sorted -wo 1M x 1M)", throughput: "0.124s (vs 3.588s)", speedup: "28.9x", parity: "exact MD5", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "infernal-fast",
        bin: "infernal-fast",
        alias: "infernal",
        dir: "tools/infernal-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Infernal 1.1.2 (cmsearch / cmscan RNA covariance models)",
        summary: "Zero-dependency Rust + C AVX-512/AVX2 Infernal 1.1.2 with .cm/.i1m binary support, i16 striped Viterbi, and banded CM DP",
        peak_throughput: "17.17s (Bakta 288 CMs, 16t) / 0.08s (minifam --rfam, 16t)",
        peak_speedup: "10.0x Bakta 288 CMs / 5.0x --rfam (16t CPU)",
        exact_parity: "100% sig hits vs Infernal 1.1.2 (med 0.00-0.10 bits, 1,070 .i1m models)",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "Uses standard Infernal .cm or cmpress .i1m covariance models",
        cache_subdir: "infernal-fast",
        example_cmd: "fastbio infernal cmsearch --cpu 16 ncRNA-regions.i1m genome.fa",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (Bakta 288 CMs vs 2.94 Mb)", throughput: "17.17s (vs 171.88s)", speedup: "10.01x", parity: "3/3 sig (med 0.00)", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (minifam --rfam)", throughput: "0.08s (vs 0.40s)", speedup: "5.00x", parity: "54/54 sig (med 0.10)", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "bowtie2-fast",
        bin: "bowtie2-fast",
        alias: "bowtie2",
        dir: "tools/bowtie2-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Bowtie 2 v2.4.2 (bowtie2 / bowtie2-build short-read aligner)",
        summary: "Clean-room Rust + C11 AVX-512BW/AVX2 Bowtie 2 v2.4.2 with 100% standard .bt2 index interop and deterministic SAM output",
        peak_throughput: "0.503s (200k PE pairs, 16t) / 0.295s (5 Mbp .bt2 build, 16t)",
        peak_speedup: "5.4-11.3x alignment (1t-16t) / 8.0x bowtie2-build (16t CPU)",
        exact_parity: "99.99-100% alignment parity & 100% bidirectional .bt2 interop",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required (uses standard Bowtie 2 .bt2 index files)",
        cache_subdir: "bowtie2-fast",
        example_cmd: "fastbio bowtie2 -p 16 -x ref_idx -1 r1.fq.gz -2 r2.fq.gz -S out.sam",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 1t (200k PE pairs --sensitive)", throughput: "4.480s (vs 50.560s)", speedup: "11.28x", parity: "99.997% exact coord", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (200k PE pairs --sensitive)", throughput: "0.503s (vs 4.939s)", speedup: "9.83x", parity: "99.997% exact coord", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (bowtie2-build 5 Mbp)", throughput: "0.295s (vs 2.360s)", speedup: "8.01x", parity: "100% .bt2 interop", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "mcl-fast",
        bin: "mcl-fast",
        alias: "mcl",
        dir: "tools/mcl-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "MCL 14-137 (Markov Cluster Algorithm)",
        summary: "Clean-room Rust + C11 AVX-512/AVX2 community-grouped SpGEMM drop-in for MCL (--abc & .mci)",
        peak_throughput: "1.254s (100k nodes / 3M edges, 16t) / 0.811s (50k / 1.5M)",
        peak_speedup: "8.7-16.3x matched CPU on 20k-100k protein graphs",
        exact_parity: "16/16 + 50k exact (ARI=1.000), 100k ARI=0.99996 (12,755 clusters)",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "mcl-fast",
        example_cmd: "fastbio mcl edges.abc --abc -I 2.0 -te 16 -o clusters.mcl",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (100k nodes / 3M edges, I=2.0)", throughput: "1.254s (vs 20.418s)", speedup: "16.3x", parity: "ARI 0.99996 (12,755)", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (50k nodes / 1.5M edges, I=2.0)", throughput: "0.811s (vs 11.219s)", speedup: "13.8x", parity: "exact (6,395)", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "cutadapt-fast",
        bin: "cutadapt-fast",
        alias: "cutadapt",
        dir: "tools/cutadapt-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Cutadapt 3.1 (adapter & quality trimming)",
        summary: "Clean-room Rust + C11 AVX-512/AVX2 SIMD prefix/Myers/Ukkonen trimmer with parallel zlib-rs gzip",
        peak_throughput: "6.1M reads/s PE plain (0.164s) / 0.978s PE .fastq.gz (1M reads, 16t)",
        peak_speedup: "14.6-19.1x 1t / 7.0-10.9x 16t (46-90x vs 1t) / 4.8x PE .gz",
        exact_parity: "40/40 + 6/6 500k-1M reads 100% byte-identical MD5 (1t == 16t)",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "cutadapt-fast",
        example_cmd: "fastbio cutadapt -j 16 -a AGATCGGAAGAGC -A AGATCGGAAGAGC -q 20 -m 30 -o r1.fq.gz -p r2.fq.gz in1.fq.gz in2.fq.gz",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (500k PE pairs = 1M reads)", throughput: "0.164s (vs 1.781s 16t / 13.04s 1t)", speedup: "10.9x (79.5x vs 1t)", parity: "exact MD5", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (500k PE .fastq.gz -> .gz)", throughput: "0.978s (vs 4.662s 16t / 39.71s 1t)", speedup: "4.8x (40.6x vs 1t)", parity: "exact MD5", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "trimmomatic-fast",
        bin: "trimmomatic-fast",
        alias: "trimmomatic",
        dir: "tools/trimmomatic-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Trimmomatic v0.32 (Illumina SE/PE adapter & quality trimming)",
        summary: "Clean-room Rust + C11 AVX-512/AVX2 SIMD Illumina trimmer with parallel zlib-rs gzip",
        peak_throughput: "7.46M reads/s PE compute (0.134s) / 0.794s PE .fastq.gz (1M reads, 16t)",
        peak_speedup: "11-21.7x compute (86.9x vs 1t) / 13.9-15.3x .fastq.gz (16t)",
        exact_parity: "23/23 + 4/4 500k-1M reads 100% byte-identical MD5 (1t == 16t)",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "trimmomatic-fast",
        example_cmd: "fastbio trimmomatic PE -threads 16 in1.fq.gz in2.fq.gz out1P.fq.gz out1U.fq.gz out2P.fq.gz out2U.fq.gz ILLUMINACLIP:TruSeq3-PE.fa:2:30:10 LEADING:3 TRAILING:3 SLIDINGWINDOW:4:15 MINLEN:36",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (500k PE pairs = 1M reads)", throughput: "0.134s (vs 2.906s 16t / 11.65s 1t)", speedup: "21.7x (86.9x vs 1t)", parity: "exact MD5", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (500k PE .fastq.gz -> .gz)", throughput: "0.794s (vs 11.07s 16t / 33.60s 1t)", speedup: "13.9x (42.3x vs 1t)", parity: "exact MD5", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "fastqc-fast",
        bin: "fastqc-fast",
        alias: "fastqc",
        dir: "tools/fastqc-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "FastQC v0.11.2 (high-throughput sequence QC, all 12 modules)",
        summary: "Clean-room Rust + C11 AVX-512/AVX2 SIMD FastQC with parallel zlib-rs decompression",
        peak_throughput: "2.27M reads/s plain (0.22s/500k) / 1.61M reads/s 4x .fastq.gz (0.62s/1M, 16t)",
        peak_speedup: "28.6x plain (33.4x vs 1t) / 12.1x 4x .fastq.gz (26.8x vs 1t)",
        exact_parity: "12/12 modules exact (100% PASS/WARN/FAIL, <=1e-11 float, -t 1 == -t 16)",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required (adapter & contaminant tables embedded)",
        cache_subdir: "fastqc-fast",
        example_cmd: "fastbio fastqc -t 16 -o qc_out/ reads_R1.fastq.gz reads_R2.fastq.gz",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (500k plain FASTQ)", throughput: "0.220s (vs 6.300s 16t / 7.340s 1t)", speedup: "28.6x (33.4x vs 1t)", parity: "12/12 exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (4x250k .fastq.gz = 1M)", throughput: "0.620s (vs 7.520s 16t / 16.62s 1t)", speedup: "12.1x (26.8x vs 1t)", parity: "12/12 exact", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "mash-fast",
        bin: "mash-fast",
        alias: "mash",
        dir: "tools/mash-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Mash v2.1 (MinHash genome/metagenome distance estimation)",
        summary: "Clean-room Rust + C11 AVX-512/AVX2 SIMD MurmurHash3 + Cap'n Proto .msh interop",
        peak_throughput: "1.06 Gbp/s sketch (0.235s/250Mbp) / 4.13M pairs/s dist (0.242s/1M, 16t)",
        peak_speedup: "13.8x dist (1M pairs) / 5.3-7.2x sketch / 8.5x screen",
        exact_parity: "100% byte-exact (sketch/dist/triangle/screen/paste/info, bidirectional .msh)",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "mash-fast",
        example_cmd: "fastbio mash sketch -p 16 -o genomes.msh *.fna.gz && fastbio mash dist -p 16 genomes.msh genomes.msh",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (1000x1000 .msh dist)", throughput: "0.242s (vs 3.332s 16t)", speedup: "13.76x matched", parity: "exact diff=0", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (50x5Mbp .fna sketch)", throughput: "0.235s (vs 1.323s 16t / 12.28s 1t)", speedup: "5.64x (52.3x vs 1t)", parity: "exact .msh", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "fastani-fast",
        bin: "fastani-fast",
        alias: "fastani",
        dir: "tools/fastani-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "FastANI v1.33 (whole-genome Average Nucleotide Identity)",
        summary: "Clean-room Rust + C11 AVX-512/AVX2 SIMD winnowed MinHash + CSR index (zero libgsl)",
        peak_throughput: "434 pairs/s all-vs-all (0.59s for 16x16 3.5Mbp genomes, 16t)",
        peak_speedup: "12.54x matched 16t / 81.29x vs 1t / 7.45x matched 1t",
        exact_parity: "156/156 exact pairs (mean |dANI| 0.020%, 0 total_frags diff, 1t == 16t)",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "fastani-fast",
        example_cmd: "fastbio fastani --ql genomes.list --rl genomes.list -t 16 --matrix -o ani.out",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (16x16 all-vs-all)", throughput: "0.59s (vs 7.40s 16t / 47.96s 1t)", speedup: "12.54x (81.29x vs 1t)", parity: "156/156 pairs", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 1t (16x16 all-vs-all)", throughput: "6.44s (vs 47.96s 1t)", speedup: "7.45x matched 1t", parity: "156/156 pairs", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "ufasta-fast",
        bin: "ufasta-fast",
        alias: "ufasta",
        dir: "tools/ufasta-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "ufasta 0.0.3 (FASTA utilities)",
        summary: "FASTA manipulation with runtime CPU dispatch and record-aligned file processing",
        peak_throughput: "one 0.0356s on 98 MiB (16t)",
        peak_speedup: "5.59x format / 3.11x sizes / 2.60x one (16t vs v0.1.0)",
        exact_parity: "53/53 SHA-256 comparisons versus v0.1.0",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "ufasta-fast",
        example_cmd: "fastbio ufasta --threads 4 one input.fa > output.fa",
        benchmarks: &[
            BenchRow { backend: "CPU one (16t, 98 MiB)", throughput: "0.0356s vs v0.1.0 0.0928s", speedup: "2.60x", parity: "exact SHA-256", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "seqtk-fast",
        bin: "seqtk-fast",
        alias: "seqtk",
        dir: "tools/seqtk-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "seqtk 1.1 (FASTA/FASTQ processing toolkit, 17 subcommands)",
        summary: "Clean-room Rust + C11 AVX-512/AVX2 SIMD seqtk with parallel ordered chunks & zlib-rs",
        peak_throughput: "6.85 GB/s comp (0.048s/1M) / 9.14 GB/s fqchk (0.036s/1M, 16t)",
        peak_speedup: "63.0x comp / 17.7x fqchk / 15.3x seq -r / 13.6x cutN (16t)",
        exact_parity: "48/48 100% byte-identical MD5 across all 17 subcommands (1t == 16t)",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "seqtk-fast",
        example_cmd: "fastbio seqtk -@ 16 seq -r reads.fastq.gz > revcomp.fastq",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (1M FASTQ comp)", throughput: "0.048s (vs 3.028s 1t)", speedup: "63.0x (6.6x @ 1t)", parity: "exact MD5", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (1M FASTQ seq -r)", throughput: "0.051s (vs 0.783s 1t)", speedup: "15.3x (3.5x @ 1t)", parity: "exact MD5", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "aragorn-fast",
        bin: "aragorn-fast",
        alias: "aragorn",
        dir: "tools/aragorn-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "ARAGORN v1.2.36 (tRNA, tmRNA, and metazoan mt-tRNA gene finder)",
        summary: "Clean-room Rust + C11 AVX-512/AVX2 SIMD & multi-threaded ARAGORN/ARWEN with zlib-rs",
        peak_throughput: "115 Mbp/s metagenome (0.55s/63Mbp) / 118 Mbp/s E. coli (0.04s, 16t)",
        peak_speedup: "69.9x archaea -i / 43.8x E. coli / 40.3x 63Mbp meta (16t; 5.3-6.2x 1t)",
        exact_parity: "36/36 0B diff across Prokka -w, -q cloverleaf, -i introns, -mt (1t == 16t)",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "aragorn-fast",
        example_cmd: "fastbio aragorn -l -gc11 -w --threads 16 genome.fna",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (Archaea 2.3Mbp -i)", throughput: "0.08s (vs 5.59s 1t)", speedup: "69.9x (5.3x @ 1t)", parity: "0B diff", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (63Mbp metagenome)", throughput: "0.55s (vs 22.18s 1t)", speedup: "40.3x (5.9x @ 1t)", parity: "0B diff", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "barrnap-fast",
        bin: "barrnap-fast",
        alias: "barrnap",
        dir: "tools/barrnap-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Barrnap 0.9 (rapid ribosomal RNA 5S/16S/23S/18S/28S/5.8S/12S prediction)",
        summary: "Clean-room Rust + C11 AVX-512/AVX2 DNA profile HMM rRNA predictor (zero Perl/nhmmer/bedtools)",
        peak_throughput: "63.3 Mbp/s cohort (0.88s/55.7Mbp) / 46.9 Mbp/s fungus (0.26s/12.2Mbp, 16t)",
        peak_speedup: "9.6x bac / 8.8x euk (16t) / 58.1x 56Mbp cohort vs 1t",
        exact_parity: "100% hits across bac/arc/euk/mito (264/264 0bp diff on 56Mbp, 1t == 16t)",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "Pass --db /path/to/barrnap/db or BARRNAP_DB (upstream .hmm files not redistributed)",
        cache_subdir: "barrnap-fast",
        example_cmd: "fastbio barrnap --kingdom bac --threads 16 genome.fna > rrna.gff",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (E. coli 4.6Mbp bac)", throughput: "0.15s (vs 1.39s 16t / 4.50s 1t)", speedup: "9.6x (30.0x vs 1t)", parity: "22/22 0bp diff", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (55.7Mbp cohort)", throughput: "0.88s (vs 5.06s 16t / 51.1s 1t)", speedup: "5.7x (58.1x vs 1t)", parity: "264/264 0bp", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "fastp-fast",
        bin: "fastp-fast",
        alias: "fastp",
        dir: "tools/fastp-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "fastp v0.23.1 (all-in-one FASTQ QC, adapter/poly-G trimming, overlap merge)",
        summary: "Clean-room Rust + C11 AVX-512/AVX2 SIMD fastp with parallel zlib-rs gzip",
        peak_throughput: "2.78M reads/s PE compute (0.36s/1M) / 1.09s PE .fastq.gz (1M, 16t)",
        peak_speedup: "8.0x SE / 5.4x PE compute (18.4x vs 1t) / 3.84x PE .gz (16t)",
        exact_parity: "17/17 100% byte-exact FASTQ, JSON summary/filtering & 1024 5-mers (1t == 16t)",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "fastp-fast",
        example_cmd: "fastbio fastp -w 16 -c -i r1.fq.gz -I r2.fq.gz -o out1.fq.gz -O out2.fq.gz",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (1M PE compute -c)", throughput: "0.360s (vs 1.955s 16t / 6.61s 1t)", speedup: "5.42x (18.4x vs 1t)", parity: "exact MD5", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (1M PE .fq.gz -c)", throughput: "1.085s (vs 4.170s 16t / 8.19s 1t)", speedup: "3.84x (7.55x vs 1t)", parity: "exact MD5", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "kallisto-fast",
        bin: "kallisto-fast",
        alias: "kallisto",
        dir: "tools/kallisto-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "kallisto v0.43.0 (RNA-seq pseudoalignment & EM transcript quantification)",
        summary: "Clean-room Rust + C11 AVX-512/AVX2 SIMD T-DBG index, k-jump quant & EM (zero HDF5)",
        peak_throughput: "2.78M reads/s SE (0.18s/500k) / 1.92M pairs/s PE (0.26s/500k, 16t)",
        peak_speedup: "9.94x SE / 6.65x PE / 6.28x PE .gz / 6.61x index (16t)",
        exact_parity: "100.0% pseudoaligned & unique reads (r=0.9999998 est_counts/TPM, 1t == 16t)",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "kallisto-fast",
        example_cmd: "fastbio kallisto quant -i transcripts.idx -o out_dir -t 16 r1.fastq.gz r2.fastq.gz",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (500k PE .fq.gz)", throughput: "0.36s (vs 2.26s 16t / 4.70s 1t)", speedup: "6.28x (13.1x vs 1t)", parity: "r=0.9999998", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (15k tx index)", throughput: "3.89s (vs 25.73s 1t)", speedup: "6.61x (6.07x @ 1t)", parity: "exact contigs", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "clustalw-fast",
        bin: "clustalw-fast",
        alias: "clustalw2",
        dir: "tools/clustalw-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "ClustalW 2.1 (progressive multiple sequence alignment & NJ/UPGMA trees)",
        summary: "Clean-room Rust + C11 AVX-512/AVX2 lane-batched Myers-Miller MSA & NJ/UPGMA",
        peak_throughput: "362 seq/s (0.829s for 300x300 prot, 16t)",
        peak_speedup: "68.3x 300x300 / 60.6x 200x300 / 32x DNA & prot (16t; 4.1-5.5x 1t)",
        exact_parity: "20/20 + 7/7 100% byte-identical (.aln & .dnd across all 7 formats, 1t == 16t)",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "clustalw-fast",
        example_cmd: "fastbio clustalw2 -INFILE=seqs.fa -ALIGN -THREADS=16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (prot 300x300)", throughput: "0.829s (vs 56.63s 1t)", speedup: "68.3x (5.5x @ 1t)", parity: "100% exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (dna 100x400)", throughput: "0.236s (vs 7.584s 1t)", speedup: "32.2x (4.1x @ 1t)", parity: "100% exact", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "samtools-fast",
        bin: "samtools-fast",
        alias: "samtools",
        dir: "tools/samtools-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "samtools 1.7 (SAM/BAM/BAI processing, 11 core subcommands)",
        summary: "Clean-room Rust + C11 AVX-512/AVX2 SIMD & parallel zlib-rs BGZF samtools (zero htslib)",
        peak_throughput: "1.15M reads/s depth (0.70s/800k) / 2.0 Gbp/s faidx (0.025s/50Mbp)",
        peak_speedup: "15.9x depth / 11.9x faidx / 8.3x fastq / 6.7x view -b / 5.2x sort (16t)",
        exact_parity: "11/11 subcommands 100% 0B MD5 + bidirectional BAM/BAI interop",
        vram: "0.00 GiB (CPU-only)",
        weights_hint: "No weights required",
        cache_subdir: "samtools-fast",
        example_cmd: "fastbio samtools sort -@ 15 -o sorted.bam aligned.bam",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (800k BAM depth)", throughput: "0.698s (vs 11.09s 16t)", speedup: "15.90x (10.05x @ 1t)", parity: "0B MD5 exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (800k BAM sort)", throughput: "0.624s (vs 3.234s 16t)", speedup: "5.18x (2.29x @ 1t)", parity: "0B MD5 (bidir)", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "mmseqs-fast",
        bin: "mmseqs-fast",
        alias: "mmseqs",
        dir: "tools/mmseqs-fast",
        cuda_so: "libmmseqs_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "MMseqs2 18-8cc5c (v0.2.0: easy-linclust, easy-cluster, easy-search, easy-linsearch)",
        summary: "Clean-room Rust + C11 AVX-512/AVX2 + CUDA 13/12 easy-linclust/cluster/search/linsearch",
        peak_throughput: "ur50_344k linclust 0.75s (16t) / sprot GPU linclust 2.62s",
        peak_speedup: "20.9x GPU search pref1 (L40; 10.1-10.4x L4) / 9.4-9.8x CPU linclust / 3.9x linsearch / 3.5x cluster",
        exact_parity: "32/32 CPU + 8/8 GPU verified (ARI=1.0, easy-linsearch MD5 050d1e42 exact, CPU==CU13==CU12)",
        vram: "0.00 GiB CPU / 1.56 GiB VRAM (CUDA 13/12 dlopen)",
        weights_hint: "No weights required",
        cache_subdir: "mmseqs-fast",
        example_cmd: "fastbio mmseqs easy-linclust seqs.fasta clu tmp --threads 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (ur50_344k linclust)", throughput: "0.75s (vs 7.31s 16t)", speedup: "9.4-9.8x", parity: "ARI=1.0 exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 / L4 (search pref1)", throughput: "20.9x L40 / 10.1-10.4x L4", speedup: "5.9-20.9x", parity: "CPU==CU13==CU12", vram: "1.56 GiB" },
        ],
    },
    ToolSpec {
        name: "blastp-fast",
        bin: "blastp-fast",
        alias: "blastp",
        dir: "tools/blastp-fast",
        cuda_so: "libblastp_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "NCBI BLAST+ 2.9.0 (blastp protein search, .pin/.phr/.psq & -subject)",
        summary: "Byte-exact Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 blastp drop-in",
        peak_throughput: "13.6 q/s L40 GPU (bench100 vs 575k Swiss-Prot) / 52.4x RTX 5090",
        peak_speedup: "4.7-4.9x L40 (100q) / 6.6x (500q) / 52.4x RTX 5090 / 2.4x CPU (500q)",
        exact_parity: "100% byte-identical cmp (34/34 verified; NCBI==CPU==CU13==CU12)",
        vram: "0.52-1.52 GiB (CUDA 13/12 dlopen)",
        weights_hint: "No weights required (reads standard NCBI makeblastdb .pin/.phr/.psq or -subject)",
        cache_subdir: "blastp-fast",
        example_cmd: "fastbio blastp -query q.fa -db swissprot -outfmt 6 -num_threads 8",
        benchmarks: &[
            BenchRow { backend: "GPU L40 CU12/13 (100q vs 575k sprot)", throughput: "7.38s / 7.72s (vs 36.27s 8t)", speedup: "4.91x / 4.70x", parity: "cmp byte-identical", vram: "0.52 GiB" },
            BenchRow { backend: "GPU L40 CU13 (500q incl. 44k-aa)", throughput: "258.2s (vs 1709.8s Xeon 8t)", speedup: "6.62x (4.73x vs v0.1)", parity: "cmp byte-identical", vram: "1.46 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (500q vs 575k)", throughput: "350.0s (vs 840.1s 16t)", speedup: "2.40x (1.25x 100q)", parity: "cmp byte-identical", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "bbduk-fast",
        bin: "bbduk-fast",
        alias: "bbduk",
        dir: "tools/bbduk-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "BBTools 38.94 BBDuk (adapter/quality trimming & PhiX k-mer filtering)",
        summary: "Byte-exact Rust + C11 AVX-512/AVX2 + zlib-rs BBDuk drop-in (zero JVM)",
        peak_throughput: "1.52M PE reads/s (0.66s / 1M PE, 16t)",
        peak_speedup: "5.20x 1M PE adapt+qtrim (16t; 8-22x 30k) / 4.68x PhiX (1t) / 6-73x less RAM",
        exact_parity: "100% byte-identical cmp (23/23 verified; 1t==16t; scalar==avx2)",
        vram: "0.00 GiB (CPU SIMD)",
        weights_hint: "No weights required (accepts standard FASTA adapter/contaminant refs)",
        cache_subdir: "bbduk-fast",
        example_cmd: "fastbio bbduk in1=R1.fq in2=R2.fq out1=c1.fq out2=c2.fq ref=adapters.fa ktrim=r k=23 mink=11 hdist=1 qtrim=rl trimq=10 tpe tbo t=16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (1M PE adapt+qtrim)", throughput: "0.66s (vs 3.43s 16t)", speedup: "5.20x wall / 5.47x CPU", parity: "cmp byte-identical", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 1t (1M SE PhiX k=31)",   throughput: "2.39s (vs 11.18s 1t)", speedup: "4.68x wall / 17.2x RAM", parity: "cmp byte-identical", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (1M SE qtrim)",      throughput: "0.63s (vs 2.63s 16t)", speedup: "4.17x wall / 15.4x CPU", parity: "cmp byte-identical", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "kaiju-fast",
        bin: "kaiju-fast",
        alias: "kaiju",
        dir: "tools/kaiju-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Kaiju (protein-level metagenomic taxonomic classifier, 8-tool suite)",
        summary: "Byte-exact Rust + C11 AVX-512/AVX2 8-way MLP FM-index Kaiju + mkbwt/mkfmi/report",
        peak_throughput: "397k PE reads/s (0.63s / 250k PE Greedy+SEG, 16t)",
        peak_speedup: "6.5-7.0x SE/PE (16t; 19-25x vs 1t) / 7.9x kaijuReport (-24x RAM)",
        exact_parity: "100% byte-exact (23/23 verified; bidirectional .fmi interop; 1t==16t)",
        vram: "0.00 GiB (CPU SIMD)",
        weights_hint: "No weights required (reads standard Kaiju .fmi & NCBI nodes.dmp/names.dmp)",
        cache_subdir: "kaiju-fast",
        example_cmd: "fastbio kaiju -t nodes.dmp -f kaiju_db.fmi -i R1.fq -j R2.fq -a greedy -e 3 -x -z 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (250k PE Greedy+SEG)", throughput: "0.63s (vs 4.39s 16t)", speedup: "6.95x (24.9x vs 1t)", parity: "100% byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (250k SE MEM/Greedy)", throughput: "0.32s / 0.33s",        speedup: "6.49x / 6.76x",       parity: "100% byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 1t (kaijuReport/Names)",   throughput: "0.38s / 0.36s",        speedup: "7.89x / 7.81x (-24x RAM)", parity: "100% byte-exact", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "picard-fast",
        bin: "picard-fast",
        alias: "picard",
        dir: "tools/picard-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Broad Picard 2.23.4 (MarkDuplicates, SortSam, metrics, 9 core SAM/BAM tools)",
        summary: "Zero-JVM / zero-htslib Rust + AVX-512/AVX2 + parallel zlib-rs BGZF Picard drop-in",
        peak_throughput: "514k PE reads/s MarkDuplicates (1.16s / 597k PE, 16t)",
        peak_speedup: "10.3x MarkDuplicates (-51-118x RAM) / 9.5x SortSam / 33.3x metrics (16t)",
        exact_parity: "100% exact (20/20 verified; bidirectional samtools .bai; 1t==16t)",
        vram: "0.00 GiB (CPU SIMD)",
        weights_hint: "No weights required",
        cache_subdir: "picard-fast",
        example_cmd: "fastbio picard MarkDuplicates I=in.bam O=marked.bam M=metrics.txt CREATE_INDEX=true --THREADS 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (MarkDuplicates 597k)", throughput: "1.16s (vs 11.92s)", speedup: "10.3x (-51x RAM)",  parity: "100% exact metrics", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (SortSam / AddRG)",     throughput: "0.83s / 0.74s",     speedup: "9.5x / 8.9x",       parity: "100% exact BAM",     vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (Insert/Align Metrics)",throughput: "0.095s / 0.118s",   speedup: "32.6x / 33.3x",     parity: "100% exact TSV",     vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "bbmerge-fast",
        bin: "bbmerge-fast",
        alias: "bbmerge",
        dir: "tools/bbmerge-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "BBTools 38.94 BBMerge (paired-end Illumina read merging & adapter detection)",
        summary: "Zero-JVM Rust + C11 AVX-512/AVX2 + parallel zlib-rs BBMerge drop-in",
        peak_throughput: "562k PE pairs/s (0.89s / 500k .fq.gz, 16t)",
        peak_speedup: "3.62x 500k .fq.gz (10-13x CPU; 23-41x 10k) / 45-103x less RAM (1t)",
        exact_parity: "100% exact seq/qual (18/18 verified; 98.9-99.2% agree; 1t==16t)",
        vram: "0.00 GiB (CPU SIMD)",
        weights_hint: "No weights required",
        cache_subdir: "bbmerge-fast",
        example_cmd: "fastbio bbmerge in1=R1.fq.gz in2=R2.fq.gz out=merged.fq.gz ihist=ihist.txt t=16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (500k PE .fq.gz E2E)", throughput: "0.89s (vs 3.22s 16t)",  speedup: "3.62x wall / 10.1x CPU", parity: "100% seq/qual exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 1t (500k PE plain .fq)",   throughput: "4.74s (vs 15.19s 1t)",  speedup: "3.20x wall / 103x RAM",  parity: "100% seq/qual exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (500k PE plain .fq)",  throughput: "4.43s (vs 6.33s disk)", speedup: "1.43x wall / 13.1x CPU", parity: "100% seq/qual exact", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "bedops-fast",
        bin: "bedops-fast",
        alias: "bedops",
        dir: "tools/bedops-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "BEDOPS 2.4.1 (bedops, sort-bed, bedmap, closest-features, bedextract)",
        summary: "Multi-call Rust + SIMD + per-chrom parallel sweep-line BEDOPS 2.4.1 drop-in",
        peak_throughput: "13.2M intervals/s bedmap (0.076s / 1M x 1M, 16t)",
        peak_speedup: "36.7x bedmap / 23-27x bedops & closest / 16.4x sort-bed (16t; 5.1x 1t)",
        exact_parity: "100% byte-exact cmp (43/43 + 48/48 --tmean; 1t==16t)",
        vram: "0.00 GiB (CPU SIMD)",
        weights_hint: "No weights required",
        cache_subdir: "bedops-fast",
        example_cmd: "fastbio bedops -m a.bed b.bed",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (bedmap 4-ops 1M x 1M)", throughput: "0.076s (vs 2.798s)", speedup: "36.69x", parity: "100% byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (bedops -m/-i/-d/-e/-p)", throughput: "0.043-0.096s",       speedup: "23.2-27.3x", parity: "100% byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (sort-bed 1M)",          throughput: "0.090s (vs 1.477s)", speedup: "16.35x (5.08x 1t)", parity: "100% byte-exact", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "seqkit-fast",
        bin: "seqkit-fast",
        alias: "seqkit",
        dir: "tools/seqkit-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "SeqKit v2.8.0 (16 FASTA/FASTQ subcommands, zero Go runtime)",
        summary: "Byte-exact Rust + C11 AVX-512BW/AVX2 + zlib-rs SeqKit v2.8.0 drop-in",
        peak_throughput: "4.20M reads/s grep -s (0.24s / 1M) | 480k seq/s translate -f 6",
        peak_speedup: "37.8x translate / 15.6x grep -s (-19x RAM) / 6.9x rmdup / 5.9x stats (16t)",
        exact_parity: "100% byte-exact cmp (64/67 verified; 1t==16t; scalar==avx2)",
        vram: "0.00 GiB (CPU SIMD)",
        weights_hint: "No weights required",
        cache_subdir: "seqkit-fast",
        example_cmd: "fastbio seqkit stats -a -T -j 16 reads.fq.gz",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (translate -f 6 200K)", throughput: "0.417s (vs 15.77s)", speedup: "37.78x (9.15x 1t)", parity: "100% byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (grep -s -p 1M fq)",    throughput: "0.238s (vs 3.713s)", speedup: "15.60x (-19x RAM)", parity: "100% byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (rmdup/stats/fx2tab)",  throughput: "0.264-0.758s",       speedup: "5.36-6.94x",        parity: "100% byte-exact", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "mummer-fast",
        bin: "mummer-fast",
        alias: "mummer",
        dir: "tools/mummer-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "MUMmer 3.22 / NUCmer 3.07 (mummer, nucmer, delta-filter, show-coords, show-snps)",
        summary: "Zero-Perl Rust + C11 SIMD + parallel SA/LCP whole-genome aligner & .delta suite",
        peak_throughput: "5 Mb pair in 0.553s (nucmer 16t) | 0.623s (mummer -mum -b -c)",
        peak_speedup: "18.7x nucmer / 15.4x --maxmatch / 14.4x mummer (16t; 2.4-2.7x 1t)",
        exact_parity: "38/38 byte-exact (mummer/delta-filter/coords/snps) + 100% SNPs + bidir .delta",
        vram: "0.00 GiB (CPU SIMD)",
        weights_hint: "No weights required",
        cache_subdir: "mummer-fast",
        example_cmd: "fastbio mummer nucmer -t 16 -p out ref.fa qry.fa",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (5 Mb nucmer default)", throughput: "0.553s (vs 10.33s)", speedup: "18.70x (2.40x 1t)", parity: "bidir .delta / 100% SNPs", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (5 Mb nucmer maxmatch)",throughput: "0.618s (vs 9.515s)", speedup: "15.40x (2.10x 1t)", parity: "bidir .delta exact",       vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (5 Mb mummer -mum -bc)",throughput: "0.623s (vs 8.938s)", speedup: "14.36x (2.74x 1t)", parity: "100% byte-exact",          vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "newick-utils-fast",
        bin: "newick-utils-fast",
        alias: "newick-utils",
        dir: "tools/newick-utils-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Newick Utilities 1.6 (12 nw_* phylogenetic tree commands)",
        summary: "Flat-arena Rust + Euler-RMQ O(1) LCA + Rayon parallel Newick Utilities drop-in",
        peak_throughput: "1M pairwise LCA distances in 0.035s (1k-leaf -mm) | 5.6M leaves/s nw_stats",
        peak_speedup: "2,156x nw_distance -mm (1k; >4,700x 2k) / 22-28x bootstrap / 7-11x 100k tree",
        exact_parity: "60/60 100% byte-exact cmp across all 12 tools (1t==16t)",
        vram: "0.00 GiB (CPU SIMD)",
        weights_hint: "No weights required",
        cache_subdir: "newick-utils-fast",
        example_cmd: "fastbio newick-utils nw_distance -m m -s l tree.nwk",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (1k-leaf nw_distance -mm)", throughput: "0.035s (vs 75.08s)", speedup: "2,156.2x (407x 1t)", parity: "100% byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (1000x2k bootstrap trees)", throughput: "0.076-0.212s",       speedup: "21.6-27.7x",        parity: "100% byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (100k-leaf single tree)",   throughput: "0.018-0.044s",       speedup: "6.7-10.9x (-6-11x RAM)", parity: "100% byte-exact", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "phylip-fast",
        bin: "phylip-fast",
        alias: "phylip",
        dir: "tools/phylip-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "PHYLIP 3.697 (neighbor, dnadist, protdist, seqboot, consense)",
        summary: "Clean-room Rust + AVX-512/AVX2 SIMD + Rayon PHYLIP 3.697 multi-call drop-in (interactive stdin + CLI)",
        peak_throughput: "100x80x200 protdist JTT in 0.265s | 500x1000 dnadist F84 in 0.072s (16t)",
        peak_speedup: "1,590x protdist JTT / 725x dnadist F84 / 52.8x neighbor NJ / 17.4x consense (16t)",
        exact_parity: "67/67 verified (neighbor RF=0 max_bl=0.0, dnadist/protdist <=2e-6, consense RF=0, 1t==16t)",
        vram: "0.00 GiB (CPU SIMD)",
        weights_hint: "No weights required",
        cache_subdir: "phylip-fast",
        example_cmd: "fastbio phylip dnadist -i alignment.phy -o dists.txt --model f84 -t 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (protdist JTT 100x80x200)", throughput: "0.265s (vs 421.46s)", speedup: "1,590.0x (123.8x 1t)", parity: "max_diff <= 2e-6", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (dnadist F84 500x1000)",    throughput: "0.072s (vs 46.79s)",  speedup: "646.5x (-4.3x RAM)",   parity: "max_diff <= 1e-6", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (neighbor NJ 2,000 taxa)",  throughput: "1.841s (vs 97.15s)",  speedup: "52.8x (25.7x 1t)",     parity: "RF=0 max_bl=0.0",  vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "bcftools-fast",
        bin: "bcftools-fast",
        alias: "bcftools",
        dir: "tools/bcftools-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "BCFtools 1.13 (view, stats, query, filter, sort, norm, concat, index, isec, reheader)",
        summary: "Zero-htslib pure-Rust + SIMD + parallel zlib-rs BGZF BCFtools 1.13 drop-in with BCF v2.2 & CSI/TBI interop",
        peak_throughput: "500k x 20-sample VCF.GZ->VCF in 0.12s | stats -s - in 0.17s | norm in 0.33s (16t)",
        peak_speedup: "18.3x view / 11.1x isec / 10.4x stats -s - / 10.0x sort / 9.0x norm (16t)",
        exact_parity: "100% byte-exact on 500k x 20-sample suite + 9/9 bidir VCF.GZ/BCF/CSI/TBI interop (1t==16t)",
        vram: "0.00 GiB (CPU SIMD)",
        weights_hint: "No weights required",
        cache_subdir: "bcftools-fast",
        example_cmd: "fastbio bcftools stats --threads 16 -s - variants.vcf.gz > stats.txt",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (500k view VCF.GZ->VCF)", throughput: "0.120s (vs 2.200s)", speedup: "18.33x (12.50x 1t)", parity: "0B exact MD5", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (625k isec / 500k stats)", throughput: "0.200s / 0.170s",    speedup: "11.05x / 10.41x",    parity: "0B exact MD5", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (200k sort / 500k norm)",  throughput: "0.210s / 0.330s",    speedup: "9.95x / 8.97x",      parity: "0B exact MD5", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "fastme-fast",
        bin: "fastme-fast",
        alias: "fastme",
        dir: "tools/fastme-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "FastME 2.1.5 (BioNJ/NJ/UNJ/TaxAdd, BalME/OLSME NNI & SPR, 9 DNA & 14 Protein models, bootstrap)",
        summary: "Clean-room Rust + AVX-512/AVX2 SIMD + Rayon FastME 2.1.5 phylogeny & distance inference drop-in",
        peak_throughput: "dna500 F84 Boot100 in 0.55s | 2k BioNJ in 0.61s | prot300 JTT+G+SPR in 0.32s (16t)",
        peak_speedup: ">652x DNA boot / 52.9x 2k BioNJ / 41.2x prot+G+SPR / 15.4x 1k SPR (16t)",
        exact_parity: "15/15 tree RF=0 max_bl=0.0, 13/13 DNA 0.00e+00, 16/16 protein verified (1t==16t)",
        vram: "0.00 GiB (CPU SIMD)",
        weights_hint: "No weights required",
        cache_subdir: "fastme-fast",
        example_cmd: "fastbio fastme -i alignment.phy -d4 -mI -s -T 16 -o tree.nwk",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (dna500 F84 Boot100)",   throughput: "0.552s (vs >360s)",  speedup: ">652x (>85x 1t)",       parity: "1t==16t MD5",    vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (mat2000 BioNJ)",        throughput: "0.612s (vs 32.34s)", speedup: "52.9x (-3.0x RAM)",     parity: "RF=0 3.2e-12",   vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 16t (prot300 JTT+G+SPR)",    throughput: "0.319s (vs 13.14s)", speedup: "41.2x (-10.4x RAM)",    parity: "RF=0 exact",     vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "vsearch-fast",
        bin: "vsearch-fast",
        alias: "vsearch",
        dir: "tools/vsearch-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "VSEARCH 2.21.1 (derep, sort, FASTQ filter/merge/stats, search_exact, usearch_global, cluster_*)",
        summary: "Clean-room Rust + AVX-512/AVX2 SIMD + Rayon + zlib-rs VSEARCH 2.21.1 drop-in",
        peak_throughput: "500k FQ fastx_uniques in 0.160s | 50k search_exact in 0.082s (1t)",
        peak_speedup: "62.8x search_exact (1t) / 38.5x fastx_uniques / 18.5x fastq_filter / 16.8x fastq_stats (16t)",
        exact_parity: "22/22 byte-exact, max_qdiff=0, det 5/5, malformed 6/6, 1t==16t",
        vram: "0.00 GiB (CPU SIMD)",
        weights_hint: "No weights required",
        cache_subdir: "vsearch-fast",
        example_cmd: "fastbio vsearch --usearch_global queries.fa --db otus.fa --id 0.97 --threads 16 --blast6out out.b6",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC AVX2 16t (500k FQ fastx_uniques)", throughput: "0.160s (vs 6.158s)", speedup: "38.5x (10.5x @ 1t)", parity: "byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "CPU EPYC AVX2 1t (50k search_exact)",      throughput: "0.082s (vs 5.140s)", speedup: "62.8x (8.1x @ 16t)", parity: "byte-exact", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "glimmer3-fast",
        bin: "glimmer3-fast",
        alias: "glimmer3",
        dir: "tools/glimmer3-fast",
        cuda_so: "",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Glimmer 3.02 (glimmer3, build-icm, long-orfs, extract, multi-extract)",
        summary: "Clean-room Rust multi-call SIMD + Rayon Glimmer 3.02 prokaryotic gene finder",
        peak_throughput: "5 Mbp 4-stage pipeline in 0.78s | 50k-ORF build-icm in 1.13s (16t)",
        peak_speedup: "92.5x build-icm / 70.2x glimmer3 -l / 45.4x 5 Mbp 4-stage (16t)",
        exact_parity: "bidirectional .icm, 98.8-99.5% stop recall, multi-extract 4/4 byte-exact, 1t==16t",
        vram: "0.00 GiB (CPU SIMD)",
        weights_hint: "No weights required",
        cache_subdir: "glimmer3-fast",
        example_cmd: "fastbio glimmer3 genome.fa model.icm out_prefix --threads 16",
        benchmarks: &[
            BenchRow { backend: "CPU AVX2 16t (50k-ORF build-icm)",   throughput: "1.128s (vs 104.3s)", speedup: "92.5x (18.9x @ 1t)", parity: "bidir .icm", vram: "0.00 GiB" },
            BenchRow { backend: "CPU AVX2 16t (5 Mbp 4-stage)",       throughput: "0.78s (vs 35.41s)",  speedup: "45.4x",              parity: "99.5% stop", vram: "0.00 GiB" },
        ],
    },
    ToolSpec {
        name: "foldmason-fast",
        bin: "foldmason-fast",
        alias: "foldmason",
        dir: "tools/foldmason-fast",
        cuda_so: "libfoldmason_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "FoldMason (v0.2.0: easy-msa, structuremsa, createdb)",
        summary: "Clean-room std-only Rust + C AVX-512/AVX2 + dual CUDA 13/12 FoldMason multiple structure aligner (CPU default)",
        peak_throughput: "cath_800 in 1.51s L40 / 1.75s L4 (337 GCUPS) | 26 globins in 0.01s CPU 16t",
        peak_speedup: "58x CPU globins / 13.7x L4 / 11.8x L40 (cath_800) / 14.3x --refine-iters 5",
        exact_parity: "+0.004 to +0.070 avg MSA LDDT, 100% BYTE-EXACT (CPU 1t==16t==CU13==CU12==fallback)",
        vram: "0.00 GiB CPU default / 0.20-0.43 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "foldmason-fast",
        example_cmd: "fastbio foldmason easy-msa struct1.pdb struct2.pdb out_prefix tmp_dir --threads 16",
        benchmarks: &[
            BenchRow { backend: "CPU AVX2 16t (26 globins / cath_100)", throughput: "0.01s / 0.07s", speedup: "58.0x / 11.7x", parity: "+0.070 LDDT", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L4 / L40 (cath_800)", throughput: "1.75s / 1.51s (vs 24.0/17.9s)", speedup: "13.7x / 11.8x", parity: "CPU==CU13==CU12", vram: "0.20-0.43 GiB" },
        ],
    },
    ToolSpec {
        name: "foldseek-fast",
        bin: "foldseek-fast",
        alias: "foldseek",
        dir: "tools/foldseek-fast",
        cuda_so: "libfoldseek_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Foldseek (v0.2.0: createdb, easy-search, search, convertalis, easy-cluster, cluster)",
        summary: "Clean-room Rust + C AVX-512/AVX2 + full Stage 2 dual CUDA 13/12 Foldseek (CPU default)",
        peak_throughput: "100q x 195k CATH50 ungapped in 1.82s L4 / 1.87s L40 / 2.03s A5000 | 1k cluster 0.48s CPU 16t",
        peak_speedup: "23.9x GPU vs stock (9.7x vs v0.1) / 11.1x cluster -tm 0.5 / 8.38x CPU 1k cluster / 12.5x createdb",
        exact_parity: "4776/4776 3Di exact, 474/474 (100%) sig recall, ARI=1.0, CPU==CU13==CU12 byte-exact",
        vram: "0.00 GiB CPU default / 0.52-0.76 GiB VRAM (--gpu 1)",
        weights_hint: "No weights required",
        cache_subdir: "foldseek-fast",
        example_cmd: "fastbio foldseek easy-search queries/ targetDB result.m8 tmp_dir --threads 16",
        benchmarks: &[
            BenchRow { backend: "CPU 16t (cluster 1k / 195k ungapped)", throughput: "0.48s / 2.65s", speedup: "8.38x / 2.27x", parity: "100% 3Di / ARI=1", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L4 / A5000 (100q x 195k CATH50)", throughput: "1.82s / 2.03s (vs 48.5s stock)", speedup: "23.9x vs stock (9.7x v0.1)", parity: "CPU==CU13==CU12", vram: "0.52-0.76 GiB" },
        ],
    },
    ToolSpec {
        name: "hhsuite-fast",
        bin: "hhsuite-fast",
        alias: "hhsuite",
        dir: "tools/hhsuite-fast",
        cuda_so: "libhhsuite_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "HH-suite 3.3.0 (hhblits, hhsearch)",
        summary: "Clean-room Rust + AVX-512/AVX2 + dual CUDA 13/12 HH-suite 3.3.0 drop-in (CPU default)",
        peak_throughput: "400-profile hhblits -n 2 in 0.50s (8t) | 6k DB hhblits -n 3 in 8.3s",
        peak_speedup: "5.5-6.4x hhblits / 4.1-5.0x hhsearch CPU (-31x RAM) / 4.1x RTX 5090 GPU",
        exact_parity: "100% byte-exact .hhr & -oa3m vs HH-suite 3.3.0 (CPU==CU13==CU12)",
        vram: "0.00 GiB CPU default / 0.21-0.65 GiB VRAM (--device cuda)",
        weights_hint: "No weights required",
        cache_subdir: "hhsuite-fast",
        example_cmd: "fastbio hhsuite hhblits -i query.a3m -d db -o out.hhr -cpu 8",
        benchmarks: &[
            BenchRow { backend: "CPU 8t (400p hhblits / hhsearch)", throughput: "0.50s / 0.35s", speedup: "6.4x / 5.0x (-31x RAM)", parity: "BYTE-EXACT", vram: "0.00 GiB" },
            BenchRow { backend: "GPU RTX 5090 / A5000 (--device cuda)", throughput: "4.1x 5090 / 2.4-3.3x 6k DB", speedup: "2.4-4.1x", parity: "CPU==CU13==CU12", vram: "0.21-0.65 GiB" },
        ],
    },
    ToolSpec {
        name: "diamond-fast",
        bin: "diamond-fast",
        alias: "diamond",
        dir: "tools/diamond-fast",
        cuda_so: "libdiamond_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "DIAMOND 2.1.24 (makedb, blastp)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 DIAMOND drop-in (CPU default)",
        peak_throughput: "500q x 575k Swiss-Prot in 1.16s L40 default / 2.29s L40 --sensitive | 4.01s CPU 16t",
        peak_speedup: "15.36x L40 --sensitive / 5.73x L40 default (49x vs 1t) / 4.00x CPU 16t --sensitive",
        exact_parity: "100.0% recall (495/495), 99.8% top-1, r=0.9948, 1t==16t==CU13==CU12 byte-exact",
        vram: "0.00 GiB CPU default / 0.57-0.68 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "diamond-fast",
        example_cmd: "fastbio diamond blastp -q queries.fa -d target.dmnd -o out.tsv -p 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (500q x 575k Swiss-Prot)", throughput: "4.01s def / 8.79s --sens", speedup: "1.66x / 4.00x (-2.5x RAM)", parity: "100% recall", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 / L4 (500q x 575k Swiss-Prot)", throughput: "1.16s def / 2.29s --sens", speedup: "5.73x / 15.36x vs 16t", parity: "CPU==CU13==CU12", vram: "0.57-0.68 GiB" },
        ],
    },
    ToolSpec {
        name: "iqtree-fast",
        bin: "iqtree-fast",
        alias: "iqtree",
        dir: "tools/iqtree-fast",
        cuda_so: "libiqtree_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "IQ-TREE 1.6.2 (ML tree search, MFP, SH-aLRT, UFBoot, DNA/AA models)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2+FMA + dual CUDA 13/12 IQ-TREE drop-in (CPU default)",
        peak_throughput: "50x2000 AA LG+G4 ML in 1.76s A5000 / 6.56s CPU 16t | 200x5000 -te in 1.34s L40",
        peak_speedup: "112.8x vs 1t / 24.1x vs 16t A5000 ML / 23.2x vs 1t / 6.5x vs 16t CPU",
        exact_parity: "11/11 DNA+AA models |dlnL|<=0.0013, RF=0, CU13==CU12==L40==A5000 0.00e+00",
        vram: "0.00 GiB CPU default / 0.23-0.70 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "iqtree-fast",
        example_cmd: "fastbio iqtree -s alignment.fa -m LG+G4 -nt 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (50x2000 AA LG+G4 ML)", throughput: "6.56s (vs 42.49s 16t)", speedup: "6.5x (23.2x @ 1t)", parity: "RF=0 exact lnL", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (50x2000 LG+G4 ML)", throughput: "1.76s / 3.10s (vs 198.4s 1t)", speedup: "112.8x / 64.0x vs 1t", parity: "0.00e+00 CU13=12", vram: "0.23-0.45 GiB" },
        ],
    },
    ToolSpec {
        name: "minimap2-fast",
        bin: "minimap2-fast",
        alias: "minimap2",
        dir: "tools/minimap2-fast",
        cuda_so: "libminimap2_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "minimap2 2.17 (map-ont, map-pb, map-hifi, sr, asm5, asm10, asm20, PAF/SAM/.mmi)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 minimap2 drop-in (CPU default)",
        peak_throughput: "10k x 4kbp HiFi in 0.59s CPU 16t / 0.95s L4 | 20k x 2kbp ONT in 1.26s CPU / 1.41s L4",
        peak_speedup: "8.79x HiFi / 6.43x ONT A5000 GPU / 1.08-1.95x CPU 16t (beats stock all 7 presets)",
        exact_parity: "100.00% primary map + strand all 7 presets, 1t==16t==L40==A5000==L4==CU13==CU12 exact",
        vram: "0.00 GiB CPU default / 0.40-1.01 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "minimap2-fast",
        example_cmd: "fastbio minimap2 -ax map-ont ref.fa reads.fq.gz -t 16 > out.sam",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (all 7 presets, 10 Mbp)", throughput: "0.59s HiFi / 1.26s ONT", speedup: "1.08-1.95x", parity: "100.00% map", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L4 (HiFi & ONT -c)", throughput: "1.10s / 0.95s HiFi", speedup: "8.79x / 7.98x", parity: "CPU==CU13==CU12", vram: "0.60-1.01 GiB" },
        ],
    },
    ToolSpec {
        name: "tblastn-fast",
        bin: "tblastn-fast",
        alias: "tblastn",
        dir: "tools/tblastn-fast",
        cuda_so: "libtblastn_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "NCBI BLAST+ 2.9.0 (tblastn, blastx; v4/v5 DB & .fa.gz)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 tblastn/blastx drop-in (CPU default)",
        peak_throughput: "tblastn 500q x 37.9M in 4.69s CPU 16t | blastx 500q x 575k Swiss-Prot in 30.0s L40",
        peak_speedup: "4.53x tblastn / 3.70x blastx CPU 16t | 7.0x blastx 575k E2E (27-33x S1+2) GPU",
        exact_parity: "98.5-99.6% recall, r=0.996-0.998, 100% frame, 13/13 CPU==CU13==CU12 byte-exact",
        vram: "0.00 GiB CPU default / 0.72-1.09 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "tblastn-fast",
        example_cmd: "fastbio tblastn -query proteins.faa -db genome_nucl_db -num_threads 16 -outfmt 6",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (tblastn 500q x 37.9M)", throughput: "4.69s (vs 21.25s 16t)", speedup: "4.53x", parity: "98.5% rec, r=0.996", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 (blastx 500q x 575k SProt)", throughput: "29.99s (7.70s S1+2)", speedup: "7.0x E2E / 27.3x S1+2", parity: "CPU==CU13==CU12", vram: "1.09 GiB" },
        ],
    },
    ToolSpec {
        name: "blastn-fast",
        bin: "blastn-fast",
        alias: "blastn",
        dir: "tools/blastn-fast",
        cuda_so: "libblastn_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "NCBI BLAST+ 2.9.0 (blastn, megablast, blastn-short, dc-megablast)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 blastn/megablast drop-in (CPU default)",
        peak_throughput: "2,000q x 37.9M in 0.28s megablast / 1.20s blastn / 1.81s short CPU 16t (0.52s L4 short)",
        peak_speedup: "6.16x short / 4.35x blastn / 3.89x megablast CPU 16t | 21.4x L4 E2E (31-63x S1+2)",
        exact_parity: "99.92-100% recall, r=0.999+, 100% strand, CPU==CU13==CU12 byte-exact all 4 tasks",
        vram: "0.00 GiB CPU default / 0.24-0.54 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "blastn-fast",
        example_cmd: "fastbio blastn -query cds.fna -db genome_nucl_db -num_threads 16 -outfmt 6",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (2,000q x 37.9M)", throughput: "0.28s mega / 1.81s short", speedup: "3.89-6.16x", parity: "100% recall/strand", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L4 (blastn-short 2,000q)", throughput: "0.52s E2E (0.22s S1+2)", speedup: "21.4x E2E / 50.5x S1+2", parity: "CPU==CU13==CU12", vram: "0.24-0.54 GiB" },
        ],
    },
    ToolSpec {
        name: "jackhmmer-fast",
        bin: "jackhmmer-fast",
        alias: "jackhmmer",
        dir: "tools/jackhmmer-fast",
        cuda_so: "libjackhmmer_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "HMMER 3.4 (phmmer, jackhmmer iterative profile HMM search)",
        summary: "Clean-room std-only Rust + AVX-512/AVX2 + dual CUDA 13/12 phmmer/jackhmmer drop-in (CPU default)",
        peak_throughput: "19q x 575k Swiss-Prot phmmer in 3.39s CPU / 6.50s L40 | jackhmmer -N 3 in 14.23s CPU",
        peak_speedup: "6.85x phmmer / 5.78x jackhmmer -N 3 CPU | 9.09x L40 vs same-node stock",
        exact_parity: "31,307/31,307 exact phmmer (max diff 0.00) | 98.95% jackhmmer -N 3 | 14/14 byte-exact",
        vram: "0.00 GiB CPU default / 0.35-0.74 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "jackhmmer-fast",
        example_cmd: "fastbio jackhmmer -N 3 --cpu 16 --tblout hits.tbl query.faa swissprot.faa",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16-32t (19q x 575k SProt)", throughput: "3.39-4.12s phm / 14.2s -N3", speedup: "4.66-6.85x", parity: "31,307/31,307 exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 (19q x 575k SProt)", throughput: "6.50s phm / 25.9s -N3", speedup: "9.09x vs same-node", parity: "CPU==CU13==CU12", vram: "0.59-0.74 GiB" },
        ],
    },
    ToolSpec {
        name: "nhmmer-fast",
        bin: "nhmmer-fast",
        alias: "nhmmer",
        dir: "tools/nhmmer-fast",
        cuda_so: "libnhmmer_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "HMMER 3.4 (nhmmer, hmmbuild, hmmalign; completes full HMMER 3.4 suite)",
        summary: "Clean-room std-only Rust + AVX-512/AVX2 + dual CUDA 13/12 nhmmer/hmmbuild/hmmalign (CPU default)",
        peak_throughput: "40 DNA HMMs x 37.9M in 1.86s CPU 16t / 3.88s L40 | hmmalign 2k DNA in 0.11s CPU",
        peak_speedup: "10.55x hmmalign / 5.10x hmmbuild / 3.33x nhmmer CPU | 15.55x L40 vs 1t stock",
        exact_parity: "100% recall (r=0.9998), 2,000/2,000 exact hmmalign cols, bidir .hmm, CPU==CU13==CU12",
        vram: "0.00 GiB CPU default / 0.34 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "nhmmer-fast",
        example_cmd: "fastbio nhmmer --cpu 16 --tblout hits.tbl query.hmm genome.fna",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (nhmmer/hmmalign)", throughput: "1.86s nhm / 0.11s align", speedup: "3.33-10.55x", parity: "100% recall/cols", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 (40 DNA HMMs x 37.9M)", throughput: "3.88s (vs 60.36s 1t)", speedup: "15.55x / 4.40x CPU", parity: "CPU==CU13==CU12", vram: "0.34 GiB" },
        ],
    },
    ToolSpec {
        name: "fimo-fast",
        bin: "fimo-fast",
        alias: "fimo",
        dir: "tools/fimo-fast",
        cuda_so: "libfimo_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "MEME Suite 4.11 (fimo, mast DNA & protein motif scanning)",
        summary: "Clean-room std-only Rust + C11 vpshufb AVX-512/AVX2 + dual CUDA 13/12 fimo/mast (CPU default)",
        peak_throughput: "50 DNA motifs x 37.9M in 1.05s CPU 16t / 1.56s L40 (0.12s GPU scan)",
        peak_speedup: "445x fimo DNA / 123x prot / 87x mast CPU 16t | 299x E2E (3,797x scan) L40 GPU",
        exact_parity: "99.1-99.9% recall, r=0.99998, 14/14 CPU==CU13==CU12 byte-exact",
        vram: "0.00 GiB CPU default / 0.24-0.48 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "fimo-fast",
        example_cmd: "fastbio fimo --thresh 1e-4 --oc fimo_out motifs.meme genome.fna",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (50 motifs x 37.9M)", throughput: "1.05s (vs 466.99s)", speedup: "445x (280x @ 1t)", parity: "99.82% rec, r=1.000", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 (50 motifs x 37.9M)", throughput: "1.56s E2E (0.12s scan)", speedup: "299x / 3,797x scan", parity: "CPU==CU13==CU12", vram: "0.48 GiB" },
        ],
    },
    ToolSpec {
        name: "viennarna-fast",
        bin: "viennarna-fast",
        alias: "viennarna",
        dir: "tools/viennarna-fast",
        cuda_so: "libviennarna_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "ViennaRNA 2.5.1 (RNAfold, RNAeval; Turner 2004 MFE, -p partition function, --MEA)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 RNAfold/RNAeval (CPU default)",
        peak_throughput: "500 RNAs MFE in 0.39s CPU 16t / 0.59s L40 | 2,000 RNAs in 1.51s CPU / 1.43s L40",
        peak_speedup: "61.5x vs 1t / 4.11x vs 16t CPU | 40.6x vs 1t / 4.34x vs 16t L40 (5 GPU archs)",
        exact_parity: "100% 0.00 kcal/mol (2,000 MFE + 1,400 eval), centroid/MEA F1=1.0000, 5 GPU archs exact",
        vram: "0.00 GiB CPU default / <=0.75 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "viennarna-fast",
        example_cmd: "fastbio viennarna RNAfold --noPS -j 16 -i transcripts.fa.gz",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (500 / 2,000 RNAs MFE)", throughput: "0.39s / 1.51s", speedup: "61.5x 1t / 4.11x 16t", parity: "100% 0.00 kcal/mol", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 (500 / 2,000 RNAs MFE)", throughput: "0.59s / 1.43s", speedup: "40.6x 1t / 4.34x 16t", parity: "CPU==5-GPU exact", vram: "<=0.75 GiB" },
        ],
    },
    ToolSpec {
        name: "psiblast-fast",
        bin: "psiblast-fast",
        alias: "psiblast",
        dir: "tools/psiblast-fast",
        cuda_so: "libpsiblast_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "NCBI BLAST+ 2.9.0 (psiblast; completes full 5-tool NCBI BLAST+ suite)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 PSI-BLAST drop-in (CPU default)",
        peak_throughput: "100q x 575k Swiss-Prot R3 in 55.4s CPU 16t / 65.3s L40 | 20q x 50k R1 in 3.8s CPU",
        peak_speedup: "3.61x R1 / 3.06x R3 575k CPU 16t | 2.60x R3 L40 GPU",
        exact_parity: "98.6-99.7% R1 (r=0.998+), 91.4% R3, valid -out_ascii_pssm round-trip, CPU==CU13==CU12",
        vram: "0.00 GiB CPU default / ~0.40 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "psiblast-fast",
        example_cmd: "fastbio psiblast -query proteins.faa -db swissprot -num_iterations 3 -num_threads 16 -outfmt 6",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (100q x 575k SProt R3)", throughput: "55.40s (vs 169.79s)", speedup: "3.06x (3.61x 50k R1)", parity: "98.6-99.7% R1", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 (100q x 575k SProt R3)", throughput: "65.29s (1-core shard)", speedup: "2.60x", parity: "CPU==CU13==CU12", vram: "~0.40 GiB" },
        ],
    },
    ToolSpec {
        name: "usalign-fast",
        bin: "usalign-fast",
        alias: "usalign",
        dir: "tools/usalign-fast",
        cuda_so: "libusalign_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "US-align 20220511 (monomer -mm 0, multimer -mm 1 Hungarian, RNA -mol RNA, batch -dir)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 US-align drop-in (CPU default)",
        peak_throughput: "100x100 (4,950 pairs) in 1.93s CPU 16t / 2.61s L40 | SCOPe 26x26 in 0.13s CPU",
        peak_speedup: "75.7x 100x100 / 74.5x SCOPe / 46x RNA / 25.3x multimer CPU | 56.0x L40 GPU",
        exact_parity: "r=0.9994 (|dTM|=0.00056), exact Hungarian 4-chain map (|dTM|=0.0000), 4 GPU archs exact",
        vram: "0.00 GiB CPU default / 180 MB RSS (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "usalign-fast",
        example_cmd: "fastbio usalign query.pdb target.pdb -mm 1 -ter 0 -outfmt 2",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (100x100 / SCOPe 26x26)", throughput: "1.93s / 0.13s", speedup: "75.7x / 74.5x", parity: "r=0.9994 exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 / A5000 (100x100, 4,950p)", throughput: "2.61s / 3.54s", speedup: "56.0x / 41.3x", parity: "CPU==CU13==CU12", vram: "180 MB RSS" },
        ],
    },
    ToolSpec {
        name: "star-fast",
        bin: "star-fast",
        alias: "star",
        dir: "tools/star-fast",
        cuda_so: "libstar_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "STAR 2.7.1a (genomeGenerate, alignReads SE/PE, native BGZF BAM, GeneCounts, 2-pass)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 STAR RNA-seq aligner (CPU default)",
        peak_throughput: "PE 100k pairs in 1.01s CPU 16t / 1.74s H100 | SE 200k in 1.16s | genomeGenerate 1.23s",
        peak_speedup: "34.2x PE / 13.9x SE / 13.4x idx CPU (-7.4x RAM) | 19.9x H100 / 16.4x A5000 / 16.1x L40",
        exact_parity: "99.85% locus, 99.94% SJ, GeneCounts r=0.99999, valid BGZF BAM, 3 GPU archs byte-exact",
        vram: "0.00 GiB CPU default / 474-501 MB RAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "star-fast",
        example_cmd: "fastbio star --runMode alignReads --genomeDir idx --readFilesIn r1.fq.gz r2.fq.gz --runThreadN 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (37.9M+GTF PE/SE/idx)", throughput: "1.01s PE / 1.16s SE", speedup: "34.2x PE / 13.9x SE", parity: "99.85% locus/SJ", vram: "0.00 GiB" },
            BenchRow { backend: "GPU H100 / A5000 / L40 (PE 100k)", throughput: "1.74s / 2.11s / 2.15s", speedup: "19.9x / 16.4x / 16.1x", parity: "CPU==CU13==CU12", vram: "474-501M RSS" },
        ],
    },
    ToolSpec {
        name: "raxml-fast",
        bin: "raxml-fast",
        alias: "raxml",
        dir: "tools/raxml-fast",
        cuda_so: "libraxml_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "RAxML 8.2.12 (raxmlHPC ML tree search -f d, rapid bootstrap -f a, eval -f e, DNA/AA)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2+FMA + dual CUDA 13/12 RAxML drop-in (CPU default)",
        peak_throughput: "-f a AA 50x1000 N=100 in 9.50s CPU 16t / 3.78s H100 | -f d AA 100x1500 in 5.84s / 2.18s",
        peak_speedup: "25.5-27.1x -f a AA / 23.4x DNA / 14.8x -f d CPU | 64.0x H100 -f a / 39.6x -f d",
        exact_parity: "8/8 -f e DNA/AA models |dlnL|<=0.0014, RF=0, -f m r>=0.99995, 12-way byte-exact",
        vram: "0.00 GiB CPU default / 0.28-1.54 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "raxml-fast",
        example_cmd: "fastbio raxml -f a -m PROTGAMMALG -p 12345 -x 12345 -# 100 -s aln.phy -n out -T 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (-f a AA N=100 / -f d)", throughput: "9.50s / 5.84s", speedup: "25.5x / 14.8x", parity: "8/8 models exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU H100 (-f a AA N=100 / -f d AA)", throughput: "3.78s / 2.18s", speedup: "64.0x / 39.6x", parity: "12-way byte-exact", vram: "0.28-1.54 GiB" },
        ],
    },
    ToolSpec {
        name: "metabat2-fast",
        bin: "metabat2-fast",
        alias: "metabat2",
        dir: "tools/metabat2-fast",
        cuda_so: "libmetabat2_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "MetaBAT 2 v2.11.2 (metagenomic contig binning from TNF + abundance depth)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2+FMA + dual CUDA 13/12 MetaBAT 2 drop-in (CPU default)",
        peak_throughput: "25k contigs (626M pairs) in 2.83s CPU 16t / 2.06s L40 | 10k contigs in 0.77s CPU",
        peak_speedup: "43.7x 25k / 43.0x 10k 16t (65.8x 1t) CPU | 63.4x L40 / 58.0x A5000 GPU",
        exact_parity: "100.00% completeness & purity (ARI_truth=1.000), 10-way CPU/GPU byte-exact",
        vram: "0.00 GiB CPU default / ~0.11 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "metabat2-fast",
        example_cmd: "fastbio metabat2 -i assembly.fa -a depth.txt -o bins/bin -t 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (25k / 10k contigs)", throughput: "2.83s / 0.77s", speedup: "43.7x / 43.0x", parity: "100% purity/comp", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 / A5000 (25k / 626M pairs)", throughput: "2.06s / 2.25s", speedup: "63.4x / 58.0x", parity: "10-way byte-exact", vram: "~0.11 GiB" },
        ],
    },
    ToolSpec {
        name: "minced-fast",
        bin: "minced-fast",
        alias: "minced",
        dir: "tools/minced-fast",
        cuda_so: "libminced_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "MinCED 0.4.2 (CRISPR array recognition in genomes & metagenomes, zero JVM)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 MinCED drop-in (CPU default)",
        peak_throughput: "111.3 Mbp metagenome in 0.18s CPU 16t / 0.65s A5000 | 2.9 Mbp genome in 0.028s",
        peak_speedup: "38.5x 111.3M / 22.1x 2.9M CPU (-13x RAM, zero JVM) | 10.8x A5000 / 9.7x L40 GPU",
        exact_parity: "100% byte-exact vs stock Java MinCED 0.4.2 (7 genomes + Aquifex + 111.3M metagenome)",
        vram: "0.00 GiB CPU default / 0.32-0.54 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "minced-fast",
        example_cmd: "fastbio minced -gff genome.fna out.txt out.gff",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (111.3M / 2.9M genome)", throughput: "0.182s / 0.028s", speedup: "38.5x / 22.1x", parity: "100% byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (111.3M metagenome)", throughput: "0.652s / 0.720s", speedup: "10.8x / 9.7x", parity: "10-way byte-exact", vram: "0.32-0.54 GiB" },
        ],
    },
    ToolSpec {
        name: "pilercr-fast",
        bin: "pilercr-fast",
        alias: "pilercr",
        dir: "tools/pilercr-fast",
        cuda_so: "libpilercr_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "PILER-CR v1.06 (fast CRISPR repeat detection & consensus reporting)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 PILER-CR drop-in (CPU default)",
        peak_throughput: "99.5 Mbp metagenome in 0.29s CPU 16t / 1.12s L40 | 2.9 Mbp genome in 0.049s",
        peak_speedup: "64.4x 99.5M / 25.4x cohort / 21.2x genome CPU | 16.7x L40 / 15.1x A5000 GPU",
        exact_parity: "49/49 (100%) recall & exact consensus vs PILER-CR 1.06, 0/80 FPs, L40/A5000/A40 exact",
        vram: "0.00 GiB CPU default / 257-278 MB RSS (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "pilercr-fast",
        example_cmd: "fastbio pilercr -in genome.fa -out crispr.txt -noinfo",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (99.5M / 2.9M genome)", throughput: "0.29s / 0.049s", speedup: "64.4x / 21.2x", parity: "49/49 exact cons", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 / A5000 / A40 (99.5M)", throughput: "1.12s / 1.24s / 1.35s", speedup: "16.7x / 15.1x / 13.8x", parity: "CPU==CU13==CU12", vram: "257-278M RSS" },
        ],
    },
    ToolSpec {
        name: "pear-fast",
        bin: "pear-fast",
        alias: "pear",
        dir: "tools/pear-fast",
        cuda_so: "libpear_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "PEAR v0.9.2 (Illumina paired-end read merger with statistical OES overlap test)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 PEAR drop-in (CPU default)",
        peak_throughput: "100k PE 250bp in 0.37s CPU 16t / 1.51s A5000 | 200k PE 150bp in 0.44s CPU 16t",
        peak_speedup: "30.3x 1t / 14.6x 16t PE250 CPU | 51.0x A5000 / 50.3x L40 vs 1t GPU",
        exact_parity: "100.00% byte-exact SHA256 vs stock PEAR 0.9.2 on 100k PE250, 10-way byte-exact",
        vram: "0.00 GiB CPU default / 0.26-0.48 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "pear-fast",
        example_cmd: "fastbio pear -f r1.fastq.gz -r r2.fastq.gz -o merged -j 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t / 1t (100k PE 250bp)", throughput: "0.37s / 2.54s", speedup: "14.6x / 30.3x", parity: "100% byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (100k PE 250bp)", throughput: "1.51s / 1.53s", speedup: "51.0x / 50.3x vs 1t", parity: "10-way byte-exact", vram: "0.26-0.48 GiB" },
        ],
    },
    ToolSpec {
        name: "fasta3-fast",
        bin: "fasta3-fast",
        alias: "fasta3",
        dir: "tools/fasta3-fast",
        cuda_so: "libfasta3_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "FASTA3 v3.4t23 (ssearch34 exact Smith-Waterman & fasta34 ktup search, protein & DNA -n)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 Farrar striped SW + dual CUDA 13/12 drop-in (CPU default)",
        peak_throughput: "ssearch 20x10k BL50 in 0.73s CPU 16t / 2.89s A5000 | DNA -n 5x500 in 0.51s CPU",
        peak_speedup: "330.5x vs 1t / 169.0x vs 16t ssearch / 96.0x DNA -n CPU | 83.4x A5000 / 76.1x L40 GPU",
        exact_parity: "100.00% mathematically exact raw SW (BL50/BL62/PAM250/PAM120/DNA -n), 11-way exact",
        vram: "0.00 GiB CPU default / 0.26-0.53 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "fasta3-fast",
        example_cmd: "fastbio fasta3 -Q -m 8 query.fa swissprot.fa -T 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (ssearch 20x10k / DNA)", throughput: "0.73s / 0.51s", speedup: "330.5x / 96.0x", parity: "100.00% exact SW", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / A40 / L40 (20x10k)", throughput: "2.89s / 2.91s / 3.17s", speedup: "83.4x / 82.9x / 76.1x", parity: "11-way byte-exact", vram: "0.26-0.53 GiB" },
        ],
    },
    ToolSpec {
        name: "jellyfish-fast",
        bin: "jellyfish-fast",
        alias: "jellyfish",
        dir: "tools/jellyfish-fast",
        cuda_so: "libjellyfish_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Jellyfish 2.3.0 (count, dump, histo, stats, query, merge, info; canonical & FASTQ -Q)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 k-mer counter (CPU default)",
        peak_throughput: "450 Mbp FASTQ k=21 -C in 1.37s CPU 16t / 3.69s A5000 | stats 0.00s | histo 0.02s",
        peak_speedup: "10.9x 1t / 6.5x 16t FASTQ CPU | >100x stats / 48x histo | 22.7x A5000 / 20.4x L40 GPU",
        exact_parity: "100.00% mathematically exact (diff=0) vs Jellyfish 2.3.0, bit-exact .jf CPU==CU13==CU12",
        vram: "0.00 GiB CPU default / 1.8-2.0 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "jellyfish-fast",
        example_cmd: "fastbio jellyfish count -m 21 -s 100M -t 16 -C reads.fq.gz -o mer_counts.jf",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t / 1t (450Mbp FASTQ)", throughput: "1.37s / 8.28s", speedup: "6.5x / 10.1x (10.9x 1M)", parity: "100.00% exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (450Mbp FASTQ)", throughput: "3.69s / 3.98s", speedup: "22.7x / 20.4x vs 1t", parity: "CPU==CU13==CU12", vram: "1.8-2.0 GiB" },
        ],
    },
    ToolSpec {
        name: "ccmpred-fast",
        bin: "ccmpred-fast",
        alias: "ccmpred",
        dir: "tools/ccmpred-fast",
        cuda_so: "libccmpred_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "CCMpred (pseudolikelihood maximization / Potts model coevolutionary contact prediction)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 CCMpred drop-in (CPU default)",
        peak_throughput: "1atzA in 0.48s CPU 16t / 0.50s A5000 | 2onk_chainA in 2.45s CPU / 1.21s A5000",
        peak_speedup: "13.9-19.2x CPU 16t | 21.0-30.3x vs CPU & 2.2-3.4x vs stock CUDA GPU (A5000/L40/A40)",
        exact_parity: "r=0.996-0.99995 vs stock (L/5=100% on 1atzA/dhfr), GPU vs CPU r=1.000000, A5000==L40==A40",
        vram: "0.00 GiB CPU default / 0.07-0.86 GiB VRAM (-d 0 / --device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "ccmpred-fast",
        example_cmd: "fastbio ccmpred -t 16 alignment.aln contacts.mat",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (1atzA / 1b70_dom)", throughput: "0.48s / 2.32s", speedup: "19.2x / 17.4x", parity: "r=0.9997 L/5=100%", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (2onk / dhfr)", throughput: "1.21s / 1.87s", speedup: "30.3x CPU / 3.4x GPU", parity: "r=1.000000 CPU", vram: "0.30-0.51 GiB" },
        ],
    },
    ToolSpec {
        name: "trnascan-fast",
        bin: "trnascan-fast",
        alias: "trnascan",
        dir: "tools/trnascan-fast",
        cuda_so: "libtrnascan_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "tRNAscan-SE (zero-Perl bacterial -B / archaeal -A / euk -E / general -G tRNA finder)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 tRNAscan-SE drop-in (CPU default)",
        peak_throughput: "E. coli 4.6M in 0.05s / Aquifex in 0.02s / 94.1M metagenome in 1.57s CPU 16t",
        peak_speedup: "528.0x E. coli / 518.5x Aquifex / 332.5x M. rum / 121.3x yeast CPU | 24.1x L40 GPU (21.9ms scan)",
        exact_parity: "99.61% recall across 5 genomes (100% non-Undet), 61/61 introns, 0 bp median diff, CPU==GPU",
        vram: "0.00 GiB CPU default / 254 MB RSS (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "trnascan-fast",
        example_cmd: "fastbio trnascan -B -q -o trnas.tab genome.fna",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (E. coli / Aquifex / yeast)", throughput: "0.05s / 0.02s / 0.27s", speedup: "528x / 518x / 121x", parity: "99.61% rec / 61/61 int", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 / A5000 (94.1M metagenome)", throughput: "9.85s / 12.8s (21.9ms S1)", speedup: "24.1x / 18.5x", parity: "CPU==CU13==CU12", vram: "254M RSS" },
        ],
    },
    ToolSpec {
        name: "hbplus-fast",
        bin: "hbplus-fast",
        alias: "hbplus",
        dir: "tools/hbplus-fast",
        cuda_so: "libhbplus_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "HBPLUS v3.2 (protein H-bond .hb2 & -N non-bonded contact .nb2 calculator, PDB/mmCIF)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 HBPLUS drop-in (CPU default)",
        peak_throughput: "200-PDB batch (649k atoms) in 0.05s CPU 16t | 7ua3A (35.6k atoms) in 0.03s CPU",
        peak_speedup: "62.0x 200-PDB / 32.7x 7ua3A / 29.9x -N batch CPU | 5.7x A5000 7ua3A -N GPU (no static cap)",
        exact_parity: "98.6-100.0% HB F1 (0.0000 A DA MAE), 99.97-100.0% -N F1, 100% bit-exact CPU==CU13==CU12",
        vram: "0.00 GiB CPU default / 6-377 MiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "hbplus-fast",
        example_cmd: "fastbio hbplus -t 16 structure.pdb",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (200-PDB / 7ua3A 35.6k)", throughput: "0.05s / 0.03s", speedup: "62.0x / 32.7x", parity: "99.5-100% F1", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (7ua3A -N / 200-PDB)", throughput: "0.56s / 1.18s", speedup: "5.7x / 2.6x", parity: "100% bit-exact", vram: "21-113 MiB" },
        ],
    },
    ToolSpec {
        name: "msms-fast",
        bin: "msms-fast",
        alias: "msms",
        dir: "tools/msms-fast",
        cuda_so: "libmsms_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "MSMS v2.6.1 (rolling-probe SES/SAS molecular surface triangulation & analytical area)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 MSMS drop-in (CPU default)",
        peak_throughput: "7ua3A (35.6k atoms) d=1.0 in 0.67s / d=3.0 in 1.16s / ases in 0.50s CPU 16t",
        peak_speedup: "8.9x d=1.0 / 6.8x d=3.0 / 7.0x ases CPU 16t | 3.9x A5000 / 3.4x L40 GPU",
        exact_parity: "1crn SAS 0.000% (r=1.00000), SES +0.030% (r=0.99896), 0.023 A surface dist, 24/24 GPU==CPU",
        vram: "0.00 GiB CPU default / 43-74 MiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "msms-fast",
        example_cmd: "fastbio msms -if protein.xyzr -of surface -af area -density 3.0 -probe_radius 1.5 -t 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (7ua3A d=1.0 / d=3.0)", throughput: "0.67s / 1.16s", speedup: "8.9x / 6.8x", parity: "SAS 0.000% / 0.023A", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (7ua3A d=1.0)", throughput: "1.54s / 1.74s", speedup: "3.9x / 3.4x", parity: "24/24 byte-exact", vram: "43 MiB" },
        ],
    },
    ToolSpec {
        name: "kmc-fast",
        bin: "kmc-fast",
        alias: "kmc",
        dir: "tools/kmc-fast",
        cuda_so: "libkmc_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "KMC 3.0.0 (kmc, kmc_dump, kmc_tools intersect/union/subtract/histogram/sort/transform)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 KMC drop-in (CPU default)",
        peak_throughput: "Aquifex in 0.05s / 450 Mbp FASTQ in 0.85s CPU 16t / 2.47s A5000 | histogram 0.01s",
        peak_speedup: "42.6x Aquifex / 7.9x 150M / 4.9x 450M / 26x histo / 15.3x intersect CPU | 9.1x A5000 GPU",
        exact_parity: "100.00% exact (diff=0) across 30 matrix cases + 5 subtools, bit-exact .kmc_pre/.kmc_suf",
        vram: "0.00 GiB CPU default / 1.8-2.3 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "kmc-fast",
        example_cmd: "fastbio kmc -k25 -t16 -ci2 -cs255 reads.fq.gz db work_tmp",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (Aquifex / 450M FASTQ)", throughput: "0.05s / 0.85s", speedup: "42.6x / 4.9x", parity: "100.00% exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (450M FASTQ k=25)", throughput: "2.47s / 2.85s", speedup: "9.1x / 7.8x vs 1t", parity: "CPU==CU13==CU12", vram: "1.8-2.0 GiB" },
        ],
    },
    ToolSpec {
        name: "dialignt-fast",
        bin: "dialignt-fast",
        alias: "dialignt",
        dir: "tools/dialignt-fast",
        cuda_so: "libdialignt_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "DIALIGN-T v0.2.2 (segment-based protein & DNA -D multiple sequence alignment)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 DIALIGN-T drop-in (CPU default)",
        peak_throughput: "dna_50 in 0.11s / dna_100 in 0.38s / dhfr_200 in 0.73s CPU 16t / 0.98s A5000",
        peak_speedup: "107.5x dna_50 / 86.9x dna_100 / 79.8x dhfr_50 / 71.7x dhfr_200 CPU | 34.0x A5000 GPU",
        exact_parity: "SP 0.97-1.02x (exceeds stock on 7/9 cohorts), 96-98% DHFR F1, 36/36 GPU==CPU exact",
        vram: "0.00 GiB CPU default / 0.30-0.53 GiB VRAM (--device gpu)",
        weights_hint: "Uses standard DIALIGN-T conf dir or --builtin-conf",
        cache_subdir: "dialignt-fast",
        example_cmd: "fastbio dialignt --threads 16 /path/to/conf family.fa aligned.fa",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (dna_50 / dhfr_200)", throughput: "0.11s / 0.73s", speedup: "107.5x / 71.7x", parity: "SP 1.01-1.02x stock", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (dna_100 / dhfr_200)", throughput: "0.98s / 2.09s", speedup: "34.0x / 24.9x", parity: "36/36 byte-exact", vram: "304-526 MiB" },
        ],
    },
    ToolSpec {
        name: "blastmask-fast",
        bin: "blastmask-fast",
        alias: "blastmask",
        dir: "tools/blastmask-fast",
        cuda_so: "libblastmask_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "NCBI BLAST+ 2.9.0 (segmasker SEG & dustmasker SDUST low-complexity masking)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 seg/dustmasker (CPU default)",
        peak_throughput: "segmasker 575k SwissProt in 1.51s CPU / 1.83s A5000 | dustmasker 111M in 0.64s / 1.00s",
        peak_speedup: "36.7-50.8x segmasker / 26.0x dustmasker CPU 16t | 30.2x A5000 seg / 18.0x L40 dust GPU",
        exact_parity: "100.00% BYTE-EXACT (diff=0) vs stock BLAST+ 2.9.0 across 575k SwissProt & 111M metagenome",
        vram: "0.00 GiB CPU default / 0.44-1.31 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "blastmask-fast",
        example_cmd: "fastbio blastmask --program segmasker -in swissprot.faa -out seg.int -t 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (575k seg / 111M dust)", throughput: "1.51s / 0.64s", speedup: "36.7x / 26.0x", parity: "100.00% byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (575k seg / 111M dust)", throughput: "1.83s / 1.00s", speedup: "30.2x / 16.6x", parity: "Stock==CPU==GPU", vram: "0.44-1.31 GiB" },
        ],
    },
    ToolSpec {
        name: "tblastx-fast",
        bin: "tblastx-fast",
        alias: "tblastx",
        dir: "tools/tblastx-fast",
        cuda_so: "libtblastx_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "NCBI BLAST+ 2.9.0 (tblastx 6-frame vs 6-frame; completes all 6 BLAST+ search engines)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 tblastx drop-in (CPU default)",
        peak_throughput: "q50 x s2000 in 0.31s CPU 16t | q20 x 38Mb genome in 1.95s CPU / 2.29s L40",
        peak_speedup: "3.32x s2000 / 2.46x 38Mb CPU 16t | 9.37x L40 / 8.48x A5000 vs 1t (1.88x vs 16t)",
        exact_parity: "100.00% pair recall (r=0.9994-1.0000), v4/v5 DB & FASTA, 12-way CPU==GPU byte-exact",
        vram: "0.00 GiB CPU default / 0.23-0.45 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "tblastx-fast",
        example_cmd: "fastbio tblastx -query cds.fna -db genome_nucl -evalue 1e-5 -outfmt 6 -num_threads 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (q50 x s2000 / 38Mb)", throughput: "0.31s / 4.24s", speedup: "3.32x / 2.46x", parity: "100.00% pair rec", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 / A5000 (q20 x 38Mb genome)", throughput: "2.29s / 2.53s", speedup: "9.37x / 8.48x vs 1t", parity: "12-way byte-exact", vram: "226-448 MiB" },
        ],
    },
    ToolSpec {
        name: "windowmasker-fast",
        bin: "windowmasker-fast",
        alias: "windowmasker",
        dir: "tools/windowmasker-fast",
        cuda_so: "libwindowmasker_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "NCBI BLAST+ 2.9.0 (windowmasker -mk_counts / -ustat / -dust / -convert)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 genome repeat masker (CPU default)",
        peak_throughput: "111M metagenome Pass 2 in 0.56s CPU / Pass 1 in 0.80s CPU / 0.77s A5000",
        peak_speedup: "74.8x Pass 2 / 52.4x Pass 1 CPU 16t | 54.4x A5000 Pass 1 (beats 16t CPU!)",
        exact_parity: "100.00% BYTE-EXACT (diff=0) vs BLAST+ 2.9.0 across 5 genomes + bidir interop + CPU==GPU",
        vram: "0.00 GiB CPU default / 0.58 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "windowmasker-fast",
        example_cmd: "fastbio windowmasker -mk_counts -in genome.fna -out counts.obinary -sformat obinary",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (111M Pass 2 / Pass 1)", throughput: "0.56s / 0.80s", speedup: "74.8x / 52.4x", parity: "100.00% byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (111M Pass 1 / Pass 2)", throughput: "0.77s / 1.16s", speedup: "54.4x / 36.1x", parity: "Stock==CPU==GPU", vram: "584 MiB" },
        ],
    },
    ToolSpec {
        name: "rpsblast-fast",
        bin: "rpsblast-fast",
        alias: "rpsblast",
        dir: "tools/rpsblast-fast",
        cuda_so: "librpsblast_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "NCBI BLAST+ 2.9.0 (rpsblast, rpstblastn 6-frame, and makeprofiledb)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 CDD/PSSM search & DB builder (CPU default)",
        peak_throughput: "rpsblast 10k x 200 prof in 3.54s CPU / 5.80s L40 | rpstblastn 500 DNA in 0.90s CPU / 1.17s L40",
        peak_speedup: "15.8x rpsblast / 12.3x rpstblastn CPU 16t | 9.53x L40 / 9.31x A5000 GPU",
        exact_parity: "97.5-99.2% recall (r=0.996-1.0), makeprofiledb->stock 100% byte-exact, CPU==CU13==CU12",
        vram: "0.00 GiB CPU default / 0.33-0.58 GiB VRAM (--device gpu)",
        weights_hint: "No weights required (reads stock NCBI RPS DBs directly)",
        cache_subdir: "rpsblast-fast",
        example_cmd: "fastbio rpsblast -query proteins.faa -db Cdd -evalue 1e-5 -outfmt 6 -num_threads 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (10k rpsblast / rpstblastn)", throughput: "3.54s / 0.90s", speedup: "15.6x / 12.3x", parity: "97.5-99.2% rec", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 / A5000 (10k / rpstblastn)", throughput: "5.80s / 1.17s", speedup: "9.53x / 9.47x", parity: "100% SHA-256==CPU", vram: "326-576 MiB" },
        ],
    },
    ToolSpec {
        name: "cdbfasta-fast",
        bin: "cdbfasta-fast",
        alias: "cdbfasta",
        dir: "tools/cdbfasta-fast",
        cuda_so: "libcdbfasta_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "CDBFASTA v0.99 & CDBYANK v0.981 (FASTA/FASTQ random-access .cidx indexing)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 cdbfasta/cdbyank drop-in (CPU default)",
        peak_throughput: "SwissProt 3M keys (-m) in 0.52s CPU | 575k in 0.14s | 2M FASTQ in 0.50s CPU / 0.94s L40",
        peak_speedup: "40.6x SwissProt -m / 12.0x 575k / 6.7x 2M FASTQ CPU 16t | 3.6x L40 / 3.3x A5000 GPU",
        exact_parity: "100.00% BIT-EXACT .cidx & cdbyank (diff=0) + bidir stock interop + Stock==CPU==GPU",
        vram: "0.00 GiB CPU default / 0.34 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "cdbfasta-fast",
        example_cmd: "fastbio cdbfasta -m swissprot.faa",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (3M -m / 575k / 2M FQ)", throughput: "0.52s / 0.14s / 0.50s", speedup: "40.6x / 12.0x / 6.7x", parity: "100.00% bit-exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 / A5000 (2M FQ / 575k)", throughput: "0.94s / 0.56s", speedup: "3.6x / 3.0x", parity: "Stock==CPU==GPU", vram: "340 MiB" },
        ],
    },
    ToolSpec {
        name: "makeblastdb-fast",
        bin: "makeblastdb-fast",
        alias: "makeblastdb",
        dir: "tools/makeblastdb-fast",
        cuda_so: "libmakeblastdb_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "NCBI BLAST+ 2.9.0 (makeblastdb & blastdbcmd v4/v5 binary database toolkit)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 BLAST DB builder & extractor (CPU default)",
        peak_throughput: "makeblastdb 575k SwissProt in 0.63s CPU / 1.01s A5000 | blastdbcmd 200k batch in 0.17s CPU",
        peak_speedup: "17.5x makeblastdb / 31.4x blastdbcmd 200k CPU 16t | 10.9x A5000 / 8.5x L40 GPU",
        exact_parity: "100.00% BIT-EXACT .phr/.psq & ISAM, stock blastp/blastn diff=0, 100% CPU==CU13==CU12",
        vram: "0.00 GiB CPU default / 0.67-0.89 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "makeblastdb-fast",
        example_cmd: "fastbio makeblastdb -in swissprot.faa -dbtype prot -parse_seqids -out swissprot_db",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (575k mkdb / 200k dbcmd)", throughput: "0.63s / 0.17s", speedup: "17.5x / 31.4x", parity: "100.00% bit-exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (575k mkdb / dbcmd)", throughput: "1.01s / 1.20s", speedup: "10.9x / 8.3x", parity: "Stock==CPU==GPU", vram: "670-892 MiB" },
        ],
    },
    ToolSpec {
        name: "psipred-fast",
        bin: "psipred-fast",
        alias: "psipred",
        dir: "tools/psipred-fast",
        cuda_so: "libpsipred_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "PSIPRED v4.0 (psipred, psipass2, seq2mtx, chkparse; zero weights bundled)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 secondary structure predictor (CPU default)",
        peak_throughput: "100 SwissProt proteins in 0.13s CPU / 5,000 proteins in 3.26s A5000 (582k aa/s)",
        peak_speedup: "526.5x 100-prot / 124.0x 2432aa CPU 16t | 152.1x A5000 (2.36x > 16t CPU at 5k)",
        exact_parity: "100/100 BYTE-EXACT vs PSIPRED v4.0 (Q3=1.0000, 0.000 diff), CU13==CU12 exact",
        vram: "0.00 GiB CPU default / 0.12-0.17 GiB VRAM (--device gpu)",
        weights_hint: "Supply upstream PSIPRED v4.0 weights*.dat via CLI or --weights-dir (none bundled)",
        cache_subdir: "psipred-fast",
        example_cmd: "fastbio psipred predict --weights-dir /path/to/psipred/data --single -i proteins.fa -o out_dir",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (100p / 2432aa)", throughput: "0.13s / 0.03s", speedup: "526.5x / 124.0x", parity: "100/100 byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (100p / 5000p)", throughput: "0.45s / 3.26s", speedup: "152.1x (582k aa/s)", parity: "Q3=100% CU13==CU12", vram: "124-166 MiB" },
        ],
    },
    ToolSpec {
        name: "bowtie1-fast",
        bin: "bowtie1-fast",
        alias: "bowtie",
        dir: "tools/bowtie1-fast",
        cuda_so: "libbowtie1_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Bowtie 1 v0.12.7 (bowtie & bowtie-build ungapped FM-index short-read aligner)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 Bowtie 1 drop-in (CPU default)",
        peak_throughput: "E.coli 1M x 50bp -v 0 in 0.68s CPU 16t | -v 2 --best in 0.93s CPU / 1.42s A5000",
        peak_speedup: "5.19x -v 0 / 4.96x bowtie-build / 3.53x -n 2 CPU | 21.0x A5000 / 18.8x L40 vs 1t",
        exact_parity: "100.00% mapped parity, bidir .ebwt diff=0, 100.000% SHA-256 CPU==L40==A5000 CU13==CU12",
        vram: "0.00 GiB CPU default / 0.25-0.63 GiB VRAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "bowtie1-fast",
        example_cmd: "fastbio bowtie -p 16 -v 2 --best ecoli_idx reads.fq out.bwt",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (1M -v 0 / build)", throughput: "0.68s / 0.68s", speedup: "5.19x / 4.96x", parity: "100.00% exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (1M -v 2 / -n 2)", throughput: "1.42s / 1.46s", speedup: "21.0x / 15.2x vs 1t", parity: "100% SHA-256==CPU", vram: "254-626 MiB" },
        ],
    },
    ToolSpec {
        name: "deltablast-fast",
        bin: "deltablast-fast",
        alias: "deltablast",
        dir: "tools/deltablast-fast",
        cuda_so: "libdeltablast_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "NCBI BLAST+ 2.9.0 (deltablast; completes 100% of the NCBI BLAST+ 2.9.0 suite)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 DELTA-BLAST drop-in (CPU default)",
        peak_throughput: "q50 x 100k DB in 2.86s CPU 16t | q500 x 100k in 19.95s CPU",
        peak_speedup: "14.07x vs 1t / 2.84-3.46x vs 16t CPU | 2.93x L40 / 2.82x A5000 vs 1t (1-CPU cgroup)",
        exact_parity: "96.8-97.0% recall (r=0.995), 98.1% domain rec, 100% SHA-256 CPU==L40==A5000 CU13==CU12",
        vram: "0.00 GiB CPU default / 0.41-0.60 GiB VRAM (--device gpu)",
        weights_hint: "No weights required (reads stock NCBI CDD/RPS & protein BLAST DBs directly)",
        cache_subdir: "deltablast-fast",
        example_cmd: "fastbio deltablast -rpsdb Cdd -db sprot -query q.fa -evalue 1e-5 -outfmt 6 -num_threads 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (q50 / q500 x 100k)", throughput: "2.86s / 19.95s", speedup: "14.07x 1t / 3.46x 16t", parity: "96.8% rec r=0.995", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 / A5000 (q50 x 100k, 1c)", throughput: "13.73s / 14.25s", speedup: "2.93x / 2.82x vs 1t", parity: "100% SHA-256==CPU", vram: "406-600 MiB" },
        ],
    },
    ToolSpec {
        name: "varscan-fast",
        bin: "varscan-fast",
        alias: "varscan",
        dir: "tools/varscan-fast",
        cuda_so: "libvarscan_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "VarScan 2 v2.3.7 (zero-JVM germline & somatic variant caller)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 VarScan 2 drop-in (CPU default)",
        peak_throughput: "500k x 4-sample in 0.134s CPU / 2M loci in 0.216s CPU / 1.53s A5000",
        peak_speedup: "259.1x 4-sample / 213.9x somatic / 197.8x 2M CPU 16t | 32.9x A5000 GPU",
        exact_parity: "31/31 checks 0 mismatches, 100% SHA-256 Stock==CPU==L40==A5000 CU13==CU12",
        vram: "0.00 GiB CPU default / 0.28-0.51 GiB RAM (--device gpu)",
        weights_hint: "No weights required",
        cache_subdir: "varscan-fast",
        example_cmd: "fastbio varscan mpileup2snp input.mpileup --output-vcf 1 -t 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (500k x 4s / 2M)", throughput: "0.134s / 0.216s", speedup: "259.1x / 197.8x", parity: "31/31 exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (500k x 4s / 2M)", throughput: "1.055s / 1.527s", speedup: "32.9x / 28.0x", parity: "100% SHA-256==Stock", vram: "288-507 MiB" },
        ],
    },
    ToolSpec {
        name: "velvet-fast",
        bin: "velvet-fast",
        alias: "velvet",
        dir: "tools/velvet-fast",
        cuda_so: "libvelvet_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Velvet v1.2.10 (velveth & velvetg de Bruijn graph assembler)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 Velvet drop-in (CPU default)",
        peak_throughput: "E.coli PE 500k in 13.96s CPU / 15.03s A5000 | shovill PE 50k in 8.11s CPU",
        peak_speedup: "2.78x shovill / 2.62x E.coli PE / 2.24x SE 1M CPU 16t | 2.43x A5000 GPU",
        exact_parity: "N50 11,822 vs 13,383, max 44,344 vs 43,211, rec 99.1%, 7/7 SHA-256 CPU==GPU",
        vram: "0.00 GiB CPU default / --device gpu CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "velvet-fast",
        example_cmd: "fastbio velvet out_dir 21 -fastq -shortPaired -separate R1.fq R2.fq",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (E.coli PE / shovill)", throughput: "13.96s / 8.11s", speedup: "2.62x / 2.78x", parity: "rec 99.1%, N50 11.8k", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (E.coli PE 500k)", throughput: "15.03s / 17.26s", speedup: "2.43x / 2.12x", parity: "7/7 SHA-256==CPU", vram: "894-897 MiB" },
        ],
    },
    ToolSpec {
        name: "idba-fast",
        bin: "idba-fast",
        alias: "idba",
        dir: "tools/idba-fast",
        cuda_so: "libidba_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "IDBA-UD v1.1.1 (idba_ud & fq2fa iterative metagenomic assembler)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 IDBA-UD drop-in (CPU default)",
        peak_throughput: "fq2fa meta_200k in 0.28s CPU | shovill idba_ud in 10.04s CPU / 8.09s L40",
        peak_speedup: "6.4x fq2fa / 2.74x idba_ud CPU 16t | 3.40x L40 CU12 / 3.09x A5000 GPU",
        exact_parity: "shovill 99.1% Jacc (N50 41,218 vs 41,216), meta_200k 99.6% truth Jacc (100% prec)",
        vram: "0.00 GiB CPU default / --device gpu CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "idba-fast",
        example_cmd: "fastbio idba --program idba_ud -r reads.fa -o out_dir --num_threads 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (fq2fa / shovill)", throughput: "0.28s / 10.04s", speedup: "6.4x / 2.74x", parity: "99.1-99.6% Jacc", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 / A5000 (shovill idba_ud)", throughput: "8.09s / 8.91s", speedup: "3.40x / 3.09x", parity: "100% SHA-256==CPU", vram: "638-641 MiB" },
        ],
    },
    ToolSpec {
        name: "blastfmt-fast",
        bin: "blastfmt-fast",
        alias: "blastfmt",
        dir: "tools/blastfmt-fast",
        cuda_so: "libblastfmt_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "NCBI BLAST+ 2.9.0 (convert2blastmask & blast_formatter)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 BLAST formatter (CPU default)",
        peak_throughput: "111M interval in 0.04s CPU | asn1_bin in 0.07s | blast_formatter bp200 in 0.05s",
        peak_speedup: "29.5x interval / 17.6x asn1_bin / 5.0x blast_formatter CPU 16t",
        exact_parity: "100.00% BYTE-EXACT convert2blastmask (incl. auto interval) & blast_formatter",
        vram: "0.00 GiB CPU default / --device gpu CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "blastfmt-fast",
        example_cmd: "fastbio blastfmt --program convert2blastmask -in mask.int -masking_algorithm dust -outfmt maskinfo_asn1_text -out mask.asnt",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (111M int / bp200)", throughput: "0.04s / 0.05s", speedup: "29.5x / 5.0x", parity: "100.00% byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (111M asn1_text)", throughput: "2.19s / 3.96s", speedup: "0.6x (init bound)", parity: "100% SHA-256==CPU", vram: "CUDA 13/12" },
        ],
    },
    ToolSpec {
        name: "soapdenovo2-fast",
        bin: "soapdenovo2-fast",
        alias: "soapdenovo2",
        dir: "tools/soapdenovo2-fast",
        cuda_so: "libsoapdenovo2_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "SOAPdenovo2 v2.04 (SOAPdenovo-63mer de Bruijn graph assembler)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 SOAPdenovo2 drop-in (CPU default)",
        peak_throughput: "shovill 50k in 2.50s CPU 16t | E.coli 500k in 25.29s CPU / 26.65s L40",
        peak_speedup: "10.38x 1t / 5.01x 16t shovill | 4.37x E.coli CPU | 4.15x L40 CU13",
        exact_parity: "N50 331 vs 333, max 1,473==1,473, rec 94-96%, 100% SHA-256 CPU==L40==A5000",
        vram: "0.00 GiB CPU default / --device gpu CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "soapdenovo2-fast",
        example_cmd: "fastbio soapdenovo2 all -s config.txt -K 31 -R -p 16 -o out_prefix",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC 16t (shovill / E.coli)", throughput: "2.50s / 25.29s", speedup: "5.01x / 4.37x", parity: "N50 331 vs 333", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 / A5000 (E.coli 500k)", throughput: "26.65s / 30.14s", speedup: "4.15x / 3.67x", parity: "100% SHA-256==CPU", vram: "CUDA 13/12" },
        ],
    },
    ToolSpec {
        name: "gffread-fast",
        bin: "gffread-fast",
        alias: "gffread",
        dir: "tools/gffread-fast",
        cuda_so: "libgffread_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Cufflinks v2.2.1 (gffread & cuffcompare GFF3/GTF toolkit)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 gffread/cuffcompare (CPU default)",
        peak_throughput: "100k -w/-x/-y in 1.14s CPU / 1.51s A5000 | cuffcompare 50k in 1.82s CPU",
        peak_speedup: "2.65x 100k / 2.42x -C/-J/-V / 1.38x cuffcompare CPU | 2.01x A5000 GPU",
        exact_parity: "100.00% BYTE-EXACT gffread (-w/-x/-y/-T) & 50k/50k cuffcompare class codes",
        vram: "0.00 GiB CPU default / --device gpu CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "gffread-fast",
        example_cmd: "fastbio gffread ann.gff -g genome.fa -w tx.fa -x cds.fa -y prot.fa",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC (100k gffread / 50k cc)", throughput: "1.14s / 1.82s", speedup: "2.65x / 1.38x", parity: "100.00% byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 / L40 (100k gffread)", throughput: "1.51s / 1.60s", speedup: "2.01x / 1.89x", parity: "100% SHA-256==CPU", vram: "CUDA 13/12" },
        ],
    },
    ToolSpec {
        name: "abyss-fast",
        bin: "abyss-fast",
        alias: "abyss",
        dir: "tools/abyss-fast",
        cuda_so: "libabyss_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "ABySS v1.5.2 (ABYSS de Bruijn graph assembler)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 ABYSS assembler (CPU default)",
        peak_throughput: "ecoli_pe500k k=31 in 9.53s CPU 16t (387 MB RSS, -40% vs stock)",
        peak_speedup: "8.34x pe500k / 7.71x se1m / 8.12x shovill CPU 16t | 3.16x L40",
        exact_parity: "Jaccard 0.9768 / Prec 0.9974 vs stock; 100% SHA-256 CPU=GPU=threads=SIMD",
        vram: "0.00 GiB CPU default / --device gpu CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "abyss-fast",
        example_cmd: "fastbio abyss -k 31 -j 16 -o unitigs.fa reads_1.fq.gz reads_2.fq.gz",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC (ecoli_pe500k / shovill)", throughput: "9.53s / 4.16s", speedup: "8.34x / 8.12x", parity: "J=0.9768 / 0.9993", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 CU13 / A5000 CU12", throughput: "32.82s / 33.32s", speedup: "3.16x / 3.11x", parity: "100% SHA-256==CPU", vram: "CUDA 13/12" },
        ],
    },
    ToolSpec {
        name: "cufflinks-fast",
        bin: "cufflinks-fast",
        alias: "cufflinks",
        dir: "tools/cufflinks-fast",
        cuda_so: "libcufflinks_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Cufflinks v2.2.1 (transcript assembly & FPKM quantification)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 Cufflinks (CPU default)",
        peak_throughput: "200k spliced PE -G quant in 0.21s SAM / 0.12s BAM CPU 16t",
        peak_speedup: "8.8x SAM / 15.3x BAM (-G) / 9.9x BAM (de novo) CPU | 2.1x L40 GPU",
        exact_parity: "pearson_r=0.999905 log1p_r=0.998371 spearman=0.999585; 100% SHA-256",
        vram: "0.00 GiB CPU default / --device gpu CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "cufflinks-fast",
        example_cmd: "fastbio cufflinks -p 16 -G ref.gtf -o out/ aligned.bam",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC (200k -G SAM / BAM)", throughput: "0.21s / 0.12s", speedup: "8.8x / 15.3x", parity: "r=0.999905", vram: "0.00 GiB" },
            BenchRow { backend: "GPU L40 CU13 (200k -G BAM)", throughput: "0.88s", speedup: "2.1x", parity: "100% SHA-256==CPU", vram: "CUDA 13/12" },
        ],
    },
    ToolSpec {
        name: "gmap-fast",
        bin: "gmap-fast",
        alias: "gmap",
        dir: "tools/gmap-fast",
        cuda_so: "libgmap_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "GMAP / GSNAP 2019-09-12 (spliced cDNA & RNA-seq aligner)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 GMAP/GSNAP (CPU default)",
        peak_throughput: "gmap 2k cDNAs in 0.25s (16t) | gsnap 50k SE 99.82% map, jF1=97.83%",
        peak_speedup: "19.8x 1t / 5.00x 16t gmap | 6.73x build | 1.62x gsnap SE (jF1 97.83%)",
        exact_parity: "gmap jF1=99.74% (==stock); gsnap SE jPrec=99.99% PE proper=99.44%",
        vram: "0.00 GiB CPU default / --device cuda CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "gmap-fast",
        example_cmd: "fastbio gmap -D db/ -d genome -t 16 -f samse cdna.fa",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC (gmap 1t / 16t)", throughput: "0.67s / 0.25s", speedup: "19.84x / 5.00x", parity: "jF1=99.74%", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A40 (gsnap SE / PE)", throughput: "1.79s / 2.42s", speedup: "1.32x / 0.51x vs 16t", parity: "100% SHA-256==CPU", vram: "CUDA 13/12" },
        ],
    },
    ToolSpec {
        name: "canu-fast",
        bin: "canu-fast",
        alias: "canu",
        dir: "tools/canu-fast",
        cuda_so: "libcanu_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Canu v1.4 (long-read assembly pipeline)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 Canu (CPU default)",
        peak_throughput: "pb500k 25x in 18.79s (8t) / 12.22s (16t) | 0.001% est. err",
        peak_speedup: "15.1x (8t) / 23.2x (16t) CPU | 5.0x A5000 CUDA (overlap 1.33x)",
        exact_parity: "5 ctgs 510kb, k21 J=0.9975, corr prec=0.9432 (>0.873 stock); 4/4 exact",
        vram: "0.00 GiB CPU default / --device cuda CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "canu-fast",
        example_cmd: "fastbio canu -p asm -d out/ genomeSize=500k -pacbio-raw reads.fa",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC (pb500k 8t / 16t)", throughput: "18.79s / 12.22s", speedup: "15.1x / 23.2x", parity: "k21 J=0.9975, 0.001%", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 (pb500k 8t)", throughput: "56.23s (ovl 2.39s)", speedup: "5.0x (ovl 1.33x)", parity: "metrics==CPU", vram: "207 MiB" },
        ],
    },
    ToolSpec {
        name: "cuffdiff-fast",
        bin: "cuffdiff-fast",
        alias: "cuffdiff",
        dir: "tools/cuffdiff-fast",
        cuda_so: "libcuffdiff_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "Cufflinks v2.2.1 (cuffdiff / cuffquant / cuffnorm)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 Cuffdiff suite (CPU default)",
        peak_throughput: "600g 2x3 reps 351k PE in 0.21s SAM / 0.20s BAM / 0.05s .cxb",
        peak_speedup: "519.6x SAM / 545.6x BAM / 2182x .cxb CPU | 65.3x A5000 CU13",
        exact_parity: "Gene DE AUC=0.9999 (==stock), Iso AUC=0.9447 (beats 0.9056), r=0.999934",
        vram: "0.00 GiB CPU default / --device gpu CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "cuffdiff-fast",
        example_cmd: "fastbio cuffdiff -p 16 -L C1,C2 -o out/ ref.gtf c1r1.bam,c1r2.bam c2r1.bam,c2r2.bam",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC (SAM / BAM / .cxb)", throughput: "0.21s / 0.20s / 0.05s", speedup: "519.6x / 545.6x / 2182x", parity: "r=0.999934", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 (CU13 / CU12)", throughput: "1.67s / 6.49s", speedup: "65.3x / 16.8x", parity: "100% SHA-256==CPU", vram: "CUDA 13/12" },
        ],
    },
    ToolSpec {
        name: "sga-fast",
        bin: "sga-fast",
        alias: "sga",
        dir: "tools/sga-fast",
        cuda_so: "libsga_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "SGA v0.10.13 (String Graph Assembler)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 SGA pipeline (CPU default)",
        peak_throughput: "200kb 35x 100bp PE 6-stage in 9.37s (1t) / 2.01s (16t)",
        peak_speedup: "5.19x e2e 16t (overlap 13.36x, assemble -t 16 2.40x) / 3.51x 1t",
        exact_parity: "1 contig 199,808 vs 199,947 bp, k31 J=0.9993 P=1.0000 R=0.9993",
        vram: "0.00 GiB CPU default / --device gpu CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "sga-fast",
        example_cmd: "fastbio sga overlap -t 16 -m 45 reads.filt.fa",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC (6-stage 1t / 16t)", throughput: "9.37s / 2.01s", speedup: "3.51x / 5.19x", parity: "k31 J=0.9993", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 (200k overlap)", throughput: "1.84s CU12 / 1.95s CU13", speedup: "0.87x vs 16t", parity: "100% SHA-256==CPU", vram: "CUDA 13/12" },
        ],
    },
    ToolSpec {
        name: "bamtools-fast",
        bin: "bamtools-fast",
        alias: "bamtools",
        dir: "tools/bamtools-fast",
        cuda_so: "libbamtools_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "BamTools v2.3.0 (BAM stats/filter/convert/sort/coverage)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 BamTools (CPU default)",
        peak_throughput: "500k PE BGZF: stats 0.10s (8M), filter 0.33s, sort 0.69s, cov 0.17s",
        peak_speedup: "6.60x stats / 10.72x fastq / 16.88x filter / 17.65x sort / 67.29x cov",
        exact_parity: "100% BYTE-EXACT vs stock on stats/count/fasta/fastq/sam/filter",
        vram: "0.00 GiB CPU default / --device gpu CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "bamtools-fast",
        example_cmd: "fastbio bamtools stats -in alignments.bam",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC (stats / filter / cov)", throughput: "0.10s / 0.33s / 0.17s", speedup: "6.60x / 16.88x / 67.29x", parity: "100% byte-exact", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 (stats / filter)", throughput: "1.70s / 2.20s", speedup: "0.54x / 0.81x vs CPU", parity: "100% byte-exact", vram: "CUDA 13/12" },
        ],
    },
    ToolSpec {
        name: "snap-fast",
        bin: "snap-fast",
        alias: "snap",
        dir: "tools/snap-fast",
        cuda_so: "libsnap_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "SNAP v1.0beta.17 (hash-table short-read aligner)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 SNAP (CPU default)",
        peak_throughput: "4.5Mb 100k 150bp: SE 0.104s (16t) / 0.453s (1t) | PE 0.165s (16t)",
        peak_speedup: "2.65x SE 16t (1.98x 1t) / 2.41x PE 1t / 2.31x PE 16t | 1.05x A5000",
        exact_parity: "100.00% SE/PE mapped, 100.00% acc@5bp, 100.00% proper-pair",
        vram: "0.00 GiB CPU default / --device gpu CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "snap-fast",
        example_cmd: "fastbio snap paired idx/ r1.fq r2.fq -o out.sam -t 16",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC (SE 1t / SE 16t / PE 16t)", throughput: "0.45s / 0.10s / 0.17s", speedup: "1.98x / 2.65x / 2.31x", parity: "100.00% mapped", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 (SE 100k)", throughput: "1.67s", speedup: "1.05x vs CPU 16t", parity: "100% SHA-256==CPU", vram: "CUDA 13/12" },
        ],
    },
    ToolSpec {
        name: "hmmbuild-fast",
        bin: "hmmbuild-fast",
        alias: "hmmbuild",
        dir: "tools/hmmbuild-fast",
        cuda_so: "libhmmbuild_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "HMMER 3.4 (hmmbuild / hmmalign / hmmemit)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 HMMER build/align/emit (CPU default)",
        peak_throughput: "hmmbuild 1000x350 in 0.016s / multi_50 in 0.043s | hmmalign 5k in 0.080s",
        peak_speedup: "29.9x hmmalign 16t (5.17x 1t) / 11.4x build / 8.17x multi_50",
        exact_parity: "Stock hmmsearch interop 199/199 hits, Pearson r=0.999487, top-20 20/20",
        vram: "0.00 GiB CPU default / --device gpu CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "hmmbuild-fast",
        example_cmd: "fastbio hmmbuild out.hmm family.sto",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC (1000x350 / align 5k)", throughput: "0.016s / 0.080s", speedup: "11.4x / 29.9x vs 1t", parity: "r=0.999487", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 (multi_50)", throughput: "0.94s", speedup: "4.7x vs 1t", parity: "100% SHA-256==CPU", vram: "CUDA 13/12" },
        ],
    },
    ToolSpec {
        name: "gcta-fast",
        bin: "gcta-fast",
        alias: "gcta",
        dir: "tools/gcta-fast",
        cuda_so: "libgcta_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "GCTA v1.93.2 beta (GRM / PCA / MLMA)",
        summary: "Clean-room std-only Rust + C11 AVX-512/AVX2 + dual CUDA 13/12 GCTA (CPU default)",
        peak_throughput: "GRM c2k in 3.21s / PCA 20 c1k in 0.09s / MLMA c1k in 1.22s (16t)",
        peak_speedup: "35.0x GRM / 9.2x PCA 1t (5.3x 16t) / 2.56x MLMA 16t | 23.1x A5000",
        exact_parity: "GRM max_abs=0.0 (c1k), PCA |cos|=1.000000, MLMA r=1.00000000",
        vram: "0.00 GiB CPU default / --device gpu CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "gcta-fast",
        example_cmd: "fastbio gcta --bfile cohort --make-grm --thread-num 16 --out out",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC (GRM c2k / PCA / MLMA)", throughput: "3.21s / 0.09s / 1.22s", speedup: "35.0x / 5.3x / 2.56x", parity: "diff=0.0, r=1.00", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 (GRM c2k CU12 / CU13)", throughput: "4.88s / 5.79s", speedup: "23.1x / 19.4x", parity: "100% SHA-256==CPU", vram: "CUDA 13/12" },
        ],
    },
    ToolSpec {
        name: "phmmer-fast",
        bin: "phmmer-fast",
        alias: "phmmer",
        dir: "tools/phmmer-fast",
        cuda_so: "libphmmer_fast_cuda.so",
        cuda_cu_file: "",
        cuda_libs: &[],
        upstream: "HMMER 3.4 (phmmer / nhmmscan / hmmfetch / hmmstat / makehmmerdb)",
        summary: "Clean-room std-only Rust + C11 striped AVX-512/AVX2 + dual CUDA 13/12 HMMER search & utils (CPU default)",
        peak_throughput: "phmmer 25x6k in 0.072s | nhmmscan 60x60 in 0.018s | hmmfetch -f in 0.005s",
        peak_speedup: "10.77x phmmer / 17.11x nhmmscan / 13.64x hmmfetch / 17.14x makehmmerdb",
        exact_parity: "recall=1.0000, r=0.99817 (phmmer) / 0.99788 (nhmmscan); hmmfetch BYTE-EXACT",
        vram: "0.00 GiB CPU default / --device gpu CUDA 13/12",
        weights_hint: "No weights required",
        cache_subdir: "phmmer-fast",
        example_cmd: "fastbio phmmer --cpu 16 --noali --tblout out.tbl query.fa db.fa",
        benchmarks: &[
            BenchRow { backend: "CPU EPYC (phmmer / nhmmscan 16t)", throughput: "0.072s / 0.018s", speedup: "10.77x / 17.11x", parity: "rec=1.0, r=0.998", vram: "0.00 GiB" },
            BenchRow { backend: "GPU A5000 (phmmer / nhmmscan)", throughput: "1.03s / 0.77s", speedup: "0.34x / 0.07x vs 1t", parity: "100% SHA-256==CPU", vram: "CUDA 13/12" },
        ],
    },
];

fn use_color() -> bool {
    env::var_os("NO_COLOR").is_none() && std::io::stdout().is_terminal()
}

fn bold(s: &str) -> String {
    if use_color() {
        format!("\x1b[1m{s}\x1b[0m")
    } else {
        s.to_string()
    }
}

fn green(s: &str) -> String {
    if use_color() {
        format!("\x1b[32m{s}\x1b[0m")
    } else {
        s.to_string()
    }
}

fn yellow(s: &str) -> String {
    if use_color() {
        format!("\x1b[33m{s}\x1b[0m")
    } else {
        s.to_string()
    }
}

fn cyan(s: &str) -> String {
    if use_color() {
        format!("\x1b[36m{s}\x1b[0m")
    } else {
        s.to_string()
    }
}

// Filter discovery only. Direct lookup and full builds use the complete registry.
fn catalog(show_all: bool) -> impl Iterator<Item = &'static ToolSpec> {
    const ADDITIONAL: &[&str] = &[
        "jet2-fast",
        "grasp-fast",
        "msms-fast",
        "trimal-fast",
        "mcl-fast",
        "newick-utils-fast",
        "phylip-fast",
        "fastme-fast",
        "iqtree-fast",
        "raxml-fast",
        "dialignt-fast",
        "cutadapt-fast",
        "trimmomatic-fast",
        "fastqc-fast",
        "bbmerge-fast",
        "pear-fast",
        "mummer-fast",
        "vsearch-fast",
        "jellyfish-fast",
        "kmc-fast",
        "velvet-fast",
        "idba-fast",
        "soapdenovo2-fast",
        "minimap2-fast",
        "star-fast",
        "bowtie1-fast",
        "gmap-fast",
        "cufflinks-fast",
        "aragorn-fast",
        "barrnap-fast",
        "glimmer3-fast",
        "fimo-fast",
        "minced-fast",
        "pilercr-fast",
        "gffread-fast",
        "picard-fast",
        "bedops-fast",
        "bcftools-fast",
        "cdbfasta-fast",
        "varscan-fast",
        "fastp-fast",
        "bbduk-fast",
        "bwamem-fast",
        "bowtie2-fast",
        "snap-fast",
        "samtools-fast",
        "bamtools-fast",
        "abyss-fast",
        "canu-fast",
        "sga-fast",
        "kallisto-fast",
        "cuffdiff-fast",
    ];
    TOOLS
        .iter()
        .filter(move |t| show_all || !ADDITIONAL.contains(&t.name))
}

fn find_tool(query: &str) -> Option<&'static ToolSpec> {
    let q = query.trim().to_ascii_lowercase();
    TOOLS.iter().find(|t| t.name == q || t.alias == q)
}

fn find_repo_root() -> Option<PathBuf> {
    if let Ok(r) = env::var("FASTBIO_ROOT") {
        let p = PathBuf::from(r);
        if p.join("tools").is_dir() {
            return Some(p);
        }
    }
    if let Ok(exe) = env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("tools").is_dir() && anc.join("scripts").is_dir() {
                return Some(anc.to_path_buf());
            }
        }
    }
    if let Ok(cwd) = env::current_dir() {
        for anc in cwd.ancestors() {
            if anc.join("tools").is_dir() && anc.join("scripts").is_dir() {
                return Some(anc.to_path_buf());
            }
        }
    }
    None
}

fn find_in_path(bin: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let cand = dir.join(bin);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn locate_tool_binary(tool: &ToolSpec) -> Option<PathBuf> {
    locate_binary_in(tool, env::current_exe().ok().as_deref(), find_repo_root, find_in_path)
}

fn locate_binary_in(
    tool: &ToolSpec,
    exe: Option<&Path>,
    root_dir: impl FnOnce() -> Option<PathBuf>,
    on_path: impl FnOnce(&str) -> Option<PathBuf>,
) -> Option<PathBuf> {
    if let Some(exe) = exe {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join(tool.bin);
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    if let Some(root) = root_dir() {
        let dist = root.join("dist").join("bin").join(tool.bin);
        if dist.is_file() {
            return Some(dist);
        }
        let target = root
            .join(tool.dir)
            .join("target")
            .join("release")
            .join(tool.bin);
        if target.is_file() {
            return Some(target);
        }
    }
    on_path(tool.bin)
}

fn locate_cuda_so(tool: &ToolSpec, bin_path: Option<&Path>) -> Option<PathBuf> {
    locate_cuda_in(tool, bin_path, find_repo_root)
}

fn locate_cuda_in(
    tool: &ToolSpec,
    bin_path: Option<&Path>,
    root_dir: impl FnOnce() -> Option<PathBuf>,
) -> Option<PathBuf> {
    if tool.cuda_so.is_empty() {
        return None;
    }
    let cu13 = tool.cuda_so.replace(".so", "_cu13.so");
    let cu12 = tool.cuda_so.replace(".so", "_cu12.so");
    if let Some(bp) = bin_path {
        if let Some(dir) = bp.parent() {
            for d in [dir.to_path_buf(), dir.join("../lib")] {
                for name in [tool.cuda_so, cu13.as_str(), cu12.as_str()] {
                    let c = d.join(name);
                    if c.is_file() {
                        return Some(c);
                    }
                }
            }
        }
    }
    if let Some(root) = root_dir() {
        for name in [tool.cuda_so, cu13.as_str(), cu12.as_str()] {
            let c = root.join("dist").join("bin").join(name);
            if c.is_file() {
                return Some(c);
            }
        }
    }
    None
}

fn cmd_help(show_all: bool) {
    println!(
        "{} v{} — AI accelerated evolution of AI tools for Bio (all CUDA, Rust, kernels)",
        bold("fastbio"),
        VERSION
    );
    println!();
    println!("{}", bold("USAGE:"));
    println!("  fastbio <command> [options]");
    println!("  fastbio <tool> [tool-args...]    (direct zero-overhead exec)");
    println!();
    println!("{}", bold("COMMANDS:"));
    println!("  list [--all]                 List tools, install status, throughput, and speedups");
    println!("  bench [tool|--all]           Show verified multi-hardware throughput (X/s) & speedup tables");
    println!("  info [tool|--all]            Show local CPU/GPU hardware or detailed info for one tool");
    println!("  doctor [--all]               Check toolchain, built binaries, ldd hygiene, and weight caches");
    println!("  build [tool|all] [--cpu-only] [--cuda-archs \"...\"]");
    println!("                               Build one or all native tools into dist/bin/");
    println!("  run <tool> [args...]         Execute a tool binary directly");
    println!("  version                      Print version");
    println!("  help [--all]                 Print this help");
    println!();
    println!("Use --all with a listing command to include additional tools.");
    println!();
    println!("{}", bold("TOOL SHORTCUTS:"));
    for t in catalog(show_all) {
        println!("  {:<12} ({:<14})  {}", t.alias, t.name, t.summary);
    }
    println!();
    println!("{}", bold("EXAMPLES:"));
    println!("  fastbio list");
    println!("  fastbio bench plmc");
    println!("  fastbio info muscle");
    println!("  fastbio build all");
    println!("  fastbio enzymm -i protein.pdb -o hits.tsv");
}

// Keep discovery state local to one listing. Never reuse paths across executions.
#[cfg(feature = "catalog-snapshot")]
#[derive(Default)]
struct CatalogSnapshot {
    exe: Option<PathBuf>,
    root: std::cell::OnceCell<Option<PathBuf>>,
    dirs: std::cell::OnceCell<Vec<PathBuf>>,
}

#[cfg(feature = "catalog-snapshot")]
impl CatalogSnapshot {
    fn locate(&self, tool: &ToolSpec) -> (Option<PathBuf>, Option<PathBuf>) {
        let root = || self.root.get_or_init(find_repo_root).clone();
        let on_path = |bin: &str| {
            let dirs = self.dirs.get_or_init(|| {
                let Some(path) = env::var_os("PATH") else { return Vec::new() };
                let mut seen = std::collections::BTreeSet::new();
                env::split_paths(&path)
                    .filter(|dir| seen.insert(dir.as_os_str().to_owned()))
                    .filter(|dir| {
                        // An empty PATH component denotes the current working directory.
                        dir.as_os_str().is_empty() || dir.is_dir()
                    })
                    .collect()
            });
            dirs.iter().map(|dir| dir.join(bin)).find(|p| p.is_file())
        };
        let bin = locate_binary_in(tool, self.exe.as_deref(), root, on_path);
        // Missing binaries always render as "not built", regardless of libraries.
        let cuda = bin.as_deref().and_then(|p| locate_cuda_in(tool, Some(p), root));
        (bin, cuda)
    }
}

fn cmd_list(show_all: bool) {
    println!(
        "{}",
        bold("fastbio — Native Rust + C + CUDA Bio Tool Catalog")
    );
    println!();
    println!(
        "{:<15} {:<10} {:<11} {:<26} {:<28} {}",
        "Tool", "Alias", "Status", "Peak Throughput", "Peak Speedup", "Exact Parity"
    );
    println!(
        "{:<15} {:<10} {:<11} {:<26} {:<28} {}",
        "--------------",
        "---------",
        "----------",
        "-------------------------",
        "---------------------------",
        "------------------------------"
    );
    #[cfg(feature = "catalog-snapshot")]
    let snapshot = CatalogSnapshot {
        exe: env::current_exe().ok(),
        ..Default::default()
    };
    for t in catalog(show_all) {
        #[cfg(feature = "catalog-snapshot")]
        let (bin, cuda) = snapshot.locate(t);
        #[cfg(not(feature = "catalog-snapshot"))]
        let (bin, cuda) = {
            let bin = locate_tool_binary(t);
            let cuda = locate_cuda_so(t, bin.as_deref());
            (bin, cuda)
        };
        let status_plain = match (&bin, &cuda) {
            (Some(_), Some(_)) => "gpu+cpu",
            (Some(_), None) => "cpu",
            (None, _) => "not built",
        };
        let status_styled = match (&bin, &cuda) {
            (Some(_), Some(_)) => green(&format!("{:<11}", status_plain)),
            (Some(_), None) => cyan(&format!("{:<11}", status_plain)),
            (None, _) => yellow(&format!("{:<11}", status_plain)),
        };
        println!(
            "{:<15} {:<10} {} {:<26} {:<28} {}",
            t.name, t.alias, status_styled, t.peak_throughput, t.peak_speedup, t.exact_parity
        );
    }
    println!();
    println!("Run `fastbio bench [tool]` for full multi-hardware tables or `fastbio build all` to compile.");
}

fn print_tool_bench(t: &ToolSpec) {
    println!("{} ({})", bold(t.name), t.upstream);
    println!(
        "  {:<26} {:<21} {:<26} {:<26} {}",
        "Backend / Hardware", "Throughput", "Speedup", "Parity", "VRAM"
    );
    println!(
        "  {:<26} {:<21} {:<26} {:<26} {}",
        "-------------------------",
        "--------------------",
        "-------------------------",
        "-------------------------",
        "--------"
    );
    for b in t.benchmarks {
        println!(
            "  {:<26} {:<21} {:<26} {:<26} {}",
            b.backend, b.throughput, b.speedup, b.parity, b.vram
        );
    }
    println!();
}

fn cmd_bench(tool_arg: Option<&str>) -> i32 {
    if let Some(q) = tool_arg.filter(|&q| q != "--all") {
        match find_tool(q) {
            Some(t) => {
                print_tool_bench(t);
                0
            }
            None => {
                eprintln!("Unknown tool: {q}. Run `fastbio list --all` to see available tools.");
                2
            }
        }
    } else {
        println!("{}", bold("fastbio — Verified Multi-Hardware Gains"));
        println!();
        for t in catalog(tool_arg == Some("--all")) {
            print_tool_bench(t);
        }
        0
    }
}

fn detect_cpu_info() -> (String, usize, Vec<&'static str>) {
    let mut model = "unknown".to_string();
    let mut flags_str = String::new();
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if let Ok(txt) = fs::read_to_string("/proc/cpuinfo") {
        for line in txt.lines() {
            if model == "unknown" && line.starts_with("model name") {
                if let Some((_, v)) = line.split_once(':') {
                    model = v.trim().to_string();
                }
            }
            if flags_str.is_empty() && line.starts_with("flags") {
                if let Some((_, v)) = line.split_once(':') {
                    flags_str = v.trim().to_string();
                }
            }
        }
    }
    let mut isa = Vec::new();
    for (flag, label) in [
        ("amx_bf16", "AMX-BF16"),
        ("avx512_bf16", "AVX-512-BF16"),
        ("avx512f", "AVX-512F"),
        ("avx2", "AVX2"),
        ("fma", "FMA"),
    ] {
        if flags_str.split_whitespace().any(|f| f == flag) {
            isa.push(label);
        }
    }
    (model, cores, isa)
}

fn run_capture(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program)
        .args(args)
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if out.status.success() {
        Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        None
    }
}

fn cmd_info(tool_arg: Option<&str>) -> i32 {
    if let Some(q) = tool_arg.filter(|&q| q != "--all") {
        let Some(t) = find_tool(q) else {
            eprintln!("Unknown tool: {q}. Run `fastbio list --all` to see available tools.");
            return 2;
        };
        let bin = locate_tool_binary(t);
        let cuda = locate_cuda_so(t, bin.as_deref());
        println!("{} ({})", bold(t.name), t.upstream);
        println!("  Summary:    {}", t.summary);
        println!("  Alias:      {}", t.alias);
        println!("  Folder:     {}", t.dir);
        println!(
            "  Binary:     {}",
            bin.as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "not built (run: fastbio build)".into())
        );
        println!(
            "  CUDA lib:   {}",
            if t.cuda_so.is_empty() {
                "n/a (CPU-only SIMD)".to_string()
            } else {
                cuda.as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "not found (CPU fallback active)".into())
            }
        );
        println!("  Throughput: {}", t.peak_throughput);
        println!("  Speedup:    {}", t.peak_speedup);
        println!("  Parity:     {}", t.exact_parity);
        println!("  Peak VRAM:  {}", t.vram);
        println!("  Weights:    {}", t.weights_hint);
        println!("  Example:    {}", t.example_cmd);
        return 0;
    }

    let (cpu_model, cores, isa) = detect_cpu_info();
    println!("{} v{}", bold("fastbio"), VERSION);
    println!("  CPU:        {} ({} logical cores)", cpu_model, cores);
    println!(
        "  CPU ISA:    {}",
        if isa.is_empty() {
            "baseline x86_64".to_string()
        } else {
            isa.join(", ")
        }
    );
    match run_capture(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
    ) {
        Some(gpus) if !gpus.is_empty() => {
            for (i, line) in gpus.lines().enumerate() {
                println!("  GPU {}:      {}", i, line.trim());
            }
        }
        _ => println!("  GPU:        none visible (CPU fallback mode)"),
    }
    let nvcc = run_capture("nvcc", &["--version"])
        .and_then(|s| s.lines().find(|l| l.contains("release")).map(|l| l.trim().to_string()))
        .unwrap_or_else(|| "not on PATH".to_string());
    println!("  nvcc:       {}", nvcc);
    if let Some(root) = find_repo_root() {
        println!("  Repo root:  {}", root.display());
    }
    println!();
    cmd_list(tool_arg == Some("--all"));
    0
}

fn check_ldd_clean(bin: &Path) -> Result<bool, String> {
    let out = Command::new("ldd")
        .arg(bin)
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err("ldd failed".to_string());
    }
    let allowed = ["linux-vdso", "libc.so", "libm.so", "libgcc_s.so", "ld-linux", "libdl.so", "libpthread.so", "librt.so"];
    let txt = String::from_utf8_lossy(&out.stdout);
    for line in txt.lines() {
        let tok = line.trim().split_whitespace().next().unwrap_or("");
        if tok.is_empty() || tok.starts_with("statically") {
            continue;
        }
        if !allowed.iter().any(|a| tok.contains(a)) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn cmd_doctor(show_all: bool) -> i32 {
    println!("{}", bold("fastbio doctor"));
    println!();
    println!("{}", bold("Toolchain:"));
    for (bin, args) in [
        ("rustc", &["--version"][..]),
        ("cargo", &["--version"][..]),
        ("cc", &["--version"][..]),
        ("nvcc", &["--version"][..]),
        ("python3", &["--version"][..]),
    ] {
        let ver = run_capture(bin, args).and_then(|s| {
            s.lines()
                .find(|l| !l.trim().is_empty() && (bin != "nvcc" || l.contains("release")))
                .or_else(|| s.lines().next())
                .map(|l| l.trim().to_string())
        });
        match ver {
            Some(v) => println!("  [{}] {:<8} {}", green("OK"), bin, v),
            None => println!("  [{}] {:<8} not found on PATH", yellow("--"), bin),
        }
    }

    println!();
    println!("{}", bold("Binaries & ldd zero-external-link check:"));
    let home = env::var("HOME").unwrap_or_default();
    for t in catalog(show_all) {
        let bin = locate_tool_binary(t);
        let cuda = locate_cuda_so(t, bin.as_deref());
        let cache_dir = PathBuf::from(&home).join(".cache/fastbio").join(t.cache_subdir);
        let cache_ok = cache_dir.is_dir();
        match bin {
            Some(ref bp) => {
                let ldd_str = match check_ldd_clean(bp) {
                    Ok(true) => "ldd=clean",
                    Ok(false) => "ldd=extra-deps",
                    Err(_) => "ldd=n/a",
                };
                println!(
                    "  [{}] {:<15} {} ({}, cuda={}, cache={})",
                    green("OK"),
                    t.name,
                    bp.display(),
                    ldd_str,
                    if cuda.is_some() { "yes" } else { "cpu-only" },
                    if cache_ok { "present" } else { "empty" }
                );
            }
            None => {
                println!(
                    "  [{}] {:<15} not built (run: fastbio build {})",
                    yellow("--"),
                    t.name,
                    t.alias
                );
            }
        }
    }
    0
}

fn cmd_build(args: &[String]) -> i32 {
    let Some(root) = find_repo_root() else {
        eprintln!("Could not locate fastbio repository root (set FASTBIO_ROOT or run inside repo).");
        return 1;
    };
    let mut cpu_only = false;
    let mut cuda_archs: Option<String> = None;
    let mut targets: Vec<&'static ToolSpec> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--cpu-only" => cpu_only = true,
            "--cuda-archs" => {
                if i + 1 >= args.len() {
                    eprintln!("--cuda-archs requires a value");
                    return 2;
                }
                i += 1;
                cuda_archs = Some(args[i].clone());
            }
            "all" => targets = TOOLS.iter().collect(),
            other => match find_tool(other) {
                Some(t) => targets.push(t),
                None => {
                    eprintln!("Unknown build target: {other}");
                    return 2;
                }
            },
        }
        i += 1;
    }
    if targets.is_empty() {
        targets = TOOLS.iter().collect();
    }

    let dist_bin = root.join("dist").join("bin");
    if let Err(e) = fs::create_dir_all(&dist_bin) {
        eprintln!("Failed to create {}: {e}", dist_bin.display());
        return 1;
    }

    let has_nvcc = !cpu_only && find_in_path("nvcc").is_some();
    let arch_str = cuda_archs
        .or_else(|| env::var("FASTBIO_CUDA_ARCHS").ok())
        .unwrap_or_else(|| {
            "-gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90".to_string()
        });

    for t in &targets {
        println!("=== Building {} ===", bold(t.name));
        let tool_dir = root.join(t.dir);
        let status = Command::new("cargo")
            .args(["build", "--release"])
            .current_dir(&tool_dir)
            .status();
        match status {
            Ok(s) if s.success() => {}
            _ => {
                eprintln!("cargo build failed for {}", t.name);
                return 1;
            }
        }
        let target_dir = env::var("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| tool_dir.join("target"));
        let bin_src = target_dir.join("release").join(t.bin);
        let bin_dst = dist_bin.join(t.bin);
        if let Err(e) = fs::copy(&bin_src, &bin_dst) {
            eprintln!("Failed to copy {} -> {}: {e}", bin_src.display(), bin_dst.display());
            return 1;
        }
        let lib_name = format!("lib{}.so", t.name.replace('-', "_"));
        let lib_src = target_dir.join("release").join(&lib_name);
        if lib_src.is_file() {
            let _ = fs::copy(&lib_src, dist_bin.join(&lib_name));
        }

        let cuda_script = tool_dir.join("scripts").join("build_cuda.sh");
        if has_nvcc && t.cuda_cu_file.is_empty() && !t.cuda_so.is_empty() {
            if !cuda_script.is_file() {
                eprintln!("{}: {} is missing", t.name, cuda_script.display());
                return 1;
            }
            println!("  scripts/build_cuda.sh -> {}", dist_bin.display());
            match Command::new("bash").arg(&cuda_script).arg(&dist_bin).status() {
                Ok(s) if s.success() => {}
                _ => {
                    eprintln!("CUDA build failed for {} (CPU binary is still usable)", t.name);
                    return 1;
                }
            }
        }
        if has_nvcc && !t.cuda_cu_file.is_empty() {
            println!("  nvcc -> {}", t.cuda_so);
            let mut cmd = Command::new("nvcc");
            cmd.args(["-O3", "--shared", "-Xcompiler", "-fPIC"]);
            for tok in arch_str.split_whitespace() {
                cmd.arg(tok);
            }
            cmd.arg("-I")
                .arg(tool_dir.join("csrc"))
                .arg(tool_dir.join("csrc").join(t.cuda_cu_file))
                .arg("-o")
                .arg(dist_bin.join(t.cuda_so));
            for lib in t.cuda_libs {
                cmd.arg(lib);
            }
            match cmd.status() {
                Ok(s) if s.success() => {}
                _ => {
                    eprintln!("nvcc failed for {} (CPU binary is still usable)", t.name);
                    return 1;
                }
            }
        }
    }
    println!(
        "{} Built {} tool(s) into {}",
        green("Done!"),
        targets.len(),
        dist_bin.display()
    );
    0
}

fn cmd_exec_tool(tool_name: &str, passthrough: &[std::ffi::OsString]) -> i32 {
    let Some(t) = find_tool(tool_name) else {
        eprintln!("Unknown command or tool: `{tool_name}`");
        eprintln!("Run `fastbio help` or `fastbio list --all` to see available tools.");
        return 2;
    };
    let Some(bin) = locate_tool_binary(t) else {
        eprintln!("Binary `{}` is not built or on PATH.", t.bin);
        eprintln!("Build it with: fastbio build {}", t.alias);
        return 127;
    };
    let mut cmd = Command::new(&bin);
    cmd.args(passthrough);
    #[cfg(unix)]
    {
        let err = cmd.exec();
        eprintln!("Failed to exec {}: {err}", bin.display());
        126
    }
    #[cfg(not(unix))]
    {
        match cmd.status() {
            Ok(s) => s.code().unwrap_or(1),
            Err(e) => {
                eprintln!("Failed to run {}: {e}", bin.display());
                126
            }
        }
    }
}

fn main() {
    // Paths after the selected tool are opaque platform strings.
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.is_empty() {
        cmd_help(false);
        return;
    }
    let second = args.get(1).map(|s| s.to_string_lossy());
    let arg = second.as_deref();
    let show_all = arg == Some("--all");
    let code = match args[0].to_string_lossy().as_ref() {
        "-h" | "--help" | "help" => {
            cmd_help(show_all);
            0
        }
        "-V" | "--version" | "version" => {
            println!("fastbio {VERSION}");
            0
        }
        "list" | "ls" => {
            cmd_list(show_all);
            0
        }
        "bench" | "benchmarks" => cmd_bench(arg),
        "info" => cmd_info(arg),
        "doctor" => cmd_doctor(show_all),
        "build" => {
            let Ok(options) = args[1..].iter().cloned().map(|s| s.into_string())
                .collect::<Result<Vec<_>, _>>() else {
                eprintln!("Build options must be valid UTF-8");
                process::exit(2);
            };
            cmd_build(&options)
        }
        "run" => {
            if args.len() < 2 {
                eprintln!("Usage: fastbio run <tool> [args...]");
                2
            } else {
                cmd_exec_tool(&args[1].to_string_lossy(), &args[2..])
            }
        }
        other => cmd_exec_tool(other, &args[1..]),
    };
    if code != 0 {
        process::exit(code);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_catalog_and_aliases() {
        assert_eq!(TOOLS.len(), 113);
        for (alias, full) in [
            ("muscle", "muscle-fast"),
            ("mafft", "mafft-fast"),
            ("famsa", "famsa-fast"),
            ("plmc", "plmc-cuda"),
            ("gemme", "gemme-fast"),
            ("catapro", "catapro-fast"),
            ("grasp", "grasp-fast"),
            ("enzymm", "enzymm-fast"),
            ("allmetal3d", "allmetal3d-fast"),
            ("squidly", "squidly-fast"),
            ("fieldtools", "fieldtools-fast"),
            ("kraken2", "kraken2-fast"),
            ("prodigal", "prodigal-fast"),
            ("fasttree", "fasttree-fast"),
            ("emboss-align", "emboss-align-fast"),
            ("hmmer", "hmmer-fast"),
            ("dssp", "dssp-fast"),
            ("tmalign", "tmalign-fast"),
            ("lolalign", "lolalign-fast"),
            ("bwamem", "bwamem-fast"),
            ("jet2", "jet2-fast"),
            ("fpocket", "fpocket-fast"),
            ("cdhit", "cdhit-fast"),
            ("clustalo", "clustalo-fast"),
            ("trimal", "trimal-fast"),
            ("propka", "propka-fast"),
            ("freesasa", "freesasa-fast"),
            ("bedtools", "bedtools-fast"),
            ("infernal", "infernal-fast"),
            ("bowtie2", "bowtie2-fast"),
            ("mcl", "mcl-fast"),
            ("cutadapt", "cutadapt-fast"),
            ("trimmomatic", "trimmomatic-fast"),
            ("fastqc", "fastqc-fast"),
            ("mash", "mash-fast"),
            ("fastani", "fastani-fast"),
            ("seqtk", "seqtk-fast"),
            ("ufasta", "ufasta-fast"),
            ("aragorn", "aragorn-fast"),
            ("barrnap", "barrnap-fast"),
            ("fastp", "fastp-fast"),
            ("kallisto", "kallisto-fast"),
            ("clustalw2", "clustalw-fast"),
            ("samtools", "samtools-fast"),
            ("mmseqs", "mmseqs-fast"),
            ("blastp", "blastp-fast"),
            ("bbduk", "bbduk-fast"),
            ("kaiju", "kaiju-fast"),
            ("picard", "picard-fast"),
            ("bbmerge", "bbmerge-fast"),
            ("bedops", "bedops-fast"),
            ("seqkit", "seqkit-fast"),
            ("mummer", "mummer-fast"),
            ("newick-utils", "newick-utils-fast"),
            ("phylip", "phylip-fast"),
            ("bcftools", "bcftools-fast"),
            ("fastme", "fastme-fast"),
            ("vsearch", "vsearch-fast"),
            ("glimmer3", "glimmer3-fast"),
            ("foldmason", "foldmason-fast"),
            ("foldseek", "foldseek-fast"),
            ("hhsuite", "hhsuite-fast"),
            ("diamond", "diamond-fast"),
            ("iqtree", "iqtree-fast"),
            ("minimap2", "minimap2-fast"),
            ("tblastn", "tblastn-fast"),
            ("blastn", "blastn-fast"),
            ("jackhmmer", "jackhmmer-fast"),
            ("nhmmer", "nhmmer-fast"),
            ("fimo", "fimo-fast"),
            ("viennarna", "viennarna-fast"),
            ("psiblast", "psiblast-fast"),
            ("usalign", "usalign-fast"),
            ("star", "star-fast"),
            ("raxml", "raxml-fast"),
            ("metabat2", "metabat2-fast"),
            ("minced", "minced-fast"),
            ("pilercr", "pilercr-fast"),
            ("pear", "pear-fast"),
            ("fasta3", "fasta3-fast"),
            ("jellyfish", "jellyfish-fast"),
            ("ccmpred", "ccmpred-fast"),
            ("trnascan", "trnascan-fast"),
            ("hbplus", "hbplus-fast"),
            ("msms", "msms-fast"),
            ("kmc", "kmc-fast"),
            ("dialignt", "dialignt-fast"),
            ("blastmask", "blastmask-fast"),
            ("tblastx", "tblastx-fast"),
            ("windowmasker", "windowmasker-fast"),
            ("rpsblast", "rpsblast-fast"),
            ("cdbfasta", "cdbfasta-fast"),
            ("makeblastdb", "makeblastdb-fast"),
            ("psipred", "psipred-fast"),
            ("bowtie", "bowtie1-fast"),
            ("deltablast", "deltablast-fast"),
            ("varscan", "varscan-fast"),
            ("velvet", "velvet-fast"),
            ("idba", "idba-fast"),
            ("blastfmt", "blastfmt-fast"),
            ("soapdenovo2", "soapdenovo2-fast"),
            ("gffread", "gffread-fast"),
            ("abyss", "abyss-fast"),
            ("cufflinks", "cufflinks-fast"),
            ("gmap", "gmap-fast"),
            ("canu", "canu-fast"),
            ("cuffdiff", "cuffdiff-fast"),
            ("sga", "sga-fast"),
            ("bamtools", "bamtools-fast"),
            ("snap", "snap-fast"),
            ("hmmbuild", "hmmbuild-fast"),
            ("gcta", "gcta-fast"),
            ("phmmer", "phmmer-fast"),
        ] {
            assert_eq!(find_tool(alias).unwrap().name, full);
            assert_eq!(find_tool(full).unwrap().alias, alias);
            assert!(!find_tool(alias).unwrap().benchmarks.is_empty());
        }
        assert!(find_tool("slae").is_none());
        assert!(find_tool("alphasurf").is_none());
        assert!(find_tool("msa-pairformer").is_none());
        assert!(find_tool("nonexistent").is_none());
        assert_eq!(find_tool("dssp").unwrap().bin, "mkdssp-fast");
        for t in TOOLS.iter().filter(|t| t.name != "dssp-fast") {
            assert_eq!(t.bin, t.name);
        }
    }

    #[cfg(feature = "catalog-snapshot")]
    #[test]
    fn listing_matches_individual_queries() {
        let snapshot = CatalogSnapshot {
            exe: env::current_exe().ok(),
            ..Default::default()
        };
        for t in catalog(true) {
            let bin = locate_tool_binary(t);
            let cuda = bin.as_deref().and_then(|p| locate_cuda_so(t, Some(p)));
            assert_eq!(snapshot.locate(t), (bin, cuda), "{}", t.name);
        }
    }

    #[test]
    fn test_bench_unknown_returns_2() {
        assert_eq!(cmd_bench(Some("nope")), 2);
        assert_eq!(cmd_info(Some("nope")), 2);
    }
}
