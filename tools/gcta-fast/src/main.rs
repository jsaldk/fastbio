mod cuda;
mod grm;
mod linalg;
mod mlma;
mod pca;
mod plink;
mod simd;

use crate::cuda::CudaBackend;
use crate::grm::{compute_grm, read_grm_bin, select_snps, write_grm_bin, write_grm_gz};
use crate::mlma::run_mlma;
use crate::pca::run_pca;
use crate::plink::read_plink;
use crate::simd::{level_name, SimdMode};
use std::env;
use std::process;
use std::time::Instant;

const VERSION: &str = "0.2.0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceMode {
    Cpu,
    Gpu,
}

#[derive(Debug)]
struct Cli {
    bfile: Option<String>,
    grm: Option<String>,
    pheno: Option<String>,
    mpheno: usize,
    out: Option<String>,
    make_grm_bin: bool,
    make_grm_gz: bool,
    pca: Option<usize>,
    mlma: bool,
    thread_num: usize,
    autosome: bool,
    maf: f64,
    device: DeviceMode,
    simd: SimdMode,
    grm_v1_diag: bool,
    version: bool,
    help: bool,
}

impl Default for Cli {
    fn default() -> Self {
        Self {
            bfile: None,
            grm: None,
            pheno: None,
            mpheno: 1,
            out: None,
            make_grm_bin: false,
            make_grm_gz: false,
            pca: None,
            mlma: false,
            thread_num: 1,
            autosome: false,
            maf: 0.0,
            device: DeviceMode::Cpu,
            simd: SimdMode::Auto,
            grm_v1_diag: true,
            version: false,
            help: false,
        }
    }
}

fn print_banner() {
    eprintln!("*******************************************************************");
    eprintln!("* gcta-fast (clean-room GCTA-compatible engine)");
    eprintln!("* version {} Linux", VERSION);
    eprintln!("*******************************************************************");
}

fn print_help() {
    print_banner();
    println!("Usage: gcta-fast [options]");
    println!("  --bfile <prefix>       PLINK binary genotype prefix (.bed/.bim/.fam)");
    println!("  --make-grm             Compute GRM and save binary files (.grm.bin/.N.bin/.id)");
    println!("  --make-grm-bin         Same as --make-grm");
    println!("  --make-grm-gz          Compute GRM and save gzipped text (.grm.gz/.id)");
    println!("  --grm <prefix>         Load binary GRM prefix (.grm.bin/.N.bin/.id)");
    println!("  --pca [k]              Perform PCA and output top k eigenvectors (default 20)");
    println!("  --mlma                 Mixed linear model association analysis");
    println!("  --pheno <file>         Phenotype file (FID IID pheno1 ...)");
    println!("  --mpheno <idx>         Phenotype column index (1-based, default 1)");
    println!("  --out <prefix>         Output file prefix");
    println!("  --thread-num <n>       Number of CPU threads (default 1)");
    println!("  --autosome             Keep autosomes (1-22) only");
    println!("  --maf <f>              Minimum minor allele frequency filter");
    println!("  --device <mode>        cpu (default), gpu, or cuda");
    println!("  --simd <mode>          auto (default), avx512, avx2, or scalar");
    println!("  --grm-v1-diag          Use classic (g-2p)^2/(2p(1-p)) diagonal instead of v2");
    println!("  --version              Show version and exit");
    println!("  --help                 Show this help message and exit");
}

fn parse_args(args: &[String]) -> Result<Cli, String> {
    let mut cli = Cli::default();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--version" | "-v" => {
                cli.version = true;
                i += 1;
            }
            "--help" | "-h" => {
                cli.help = true;
                i += 1;
            }
            "--bfile" => {
                i += 1;
                cli.bfile = Some(args.get(i).ok_or("missing value for --bfile")?.clone());
                i += 1;
            }
            "--grm" | "--grm-bin" => {
                i += 1;
                cli.grm = Some(args.get(i).ok_or("missing value for --grm")?.clone());
                i += 1;
            }
            "--pheno" => {
                i += 1;
                cli.pheno = Some(args.get(i).ok_or("missing value for --pheno")?.clone());
                i += 1;
            }
            "--mpheno" => {
                i += 1;
                let s = args.get(i).ok_or("missing value for --mpheno")?;
                let v = s.parse::<usize>().map_err(|_| format!("invalid --mpheno value '{}'", s))?;
                if v == 0 {
                    return Err("--mpheno must be >= 1".to_string());
                }
                cli.mpheno = v;
                i += 1;
            }
            "--out" => {
                i += 1;
                cli.out = Some(args.get(i).ok_or("missing value for --out")?.clone());
                i += 1;
            }
            "--make-grm" | "--make-grm-bin" => {
                cli.make_grm_bin = true;
                i += 1;
            }
            "--make-grm-gz" => {
                cli.make_grm_gz = true;
                i += 1;
            }
            "--pca" => {
                if let Some(next) = args.get(i + 1) {
                    if !next.starts_with('-') {
                        let k = next
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --pca value '{}'", next))?;
                        if k == 0 {
                            return Err("--pca must be >= 1".to_string());
                        }
                        cli.pca = Some(k);
                        i += 2;
                        continue;
                    }
                }
                cli.pca = Some(20);
                i += 1;
            }
            "--mlma" => {
                cli.mlma = true;
                i += 1;
            }
            "--thread-num" | "--threads" => {
                i += 1;
                let s = args.get(i).ok_or("missing value for --thread-num")?;
                let n = s
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --thread-num value '{}'", s))?;
                if n == 0 {
                    return Err("--thread-num must be >= 1".to_string());
                }
                cli.thread_num = n;
                i += 1;
            }
            "--autosome" => {
                cli.autosome = true;
                i += 1;
            }
            "--maf" => {
                i += 1;
                let s = args.get(i).ok_or("missing value for --maf")?;
                let v = s.parse::<f64>().map_err(|_| format!("invalid --maf value '{}'", s))?;
                if !(0.0..=0.5).contains(&v) {
                    return Err("--maf must be in [0, 0.5]".to_string());
                }
                cli.maf = v;
                i += 1;
            }
            "--device" => {
                i += 1;
                let s = args.get(i).ok_or("missing value for --device")?;
                cli.device = match s.to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    other => {
                        return Err(format!(
                            "invalid --device value '{}' (expected cpu, gpu, or cuda)",
                            other
                        ))
                    }
                };
                i += 1;
            }
            "--simd" => {
                i += 1;
                let s = args.get(i).ok_or("missing value for --simd")?;
                cli.simd = SimdMode::parse(s)?;
                i += 1;
            }
            "--grm-v1-diag" => {
                cli.grm_v1_diag = true;
                i += 1;
            }
            other => {
                return Err(format!("unrecognized option: {}", other));
            }
        }
    }
    Ok(cli)
}

fn run(cli: &Cli) -> Result<(), String> {
    if cli.help {
        print_help();
        return Ok(());
    }
    if cli.version {
        print_banner();
        println!("gcta-fast {}", VERSION);
        return Ok(());
    }

    let t0 = Instant::now();
    print_banner();

    let out_prefix = cli
        .out
        .as_deref()
        .ok_or_else(|| "missing the --out option".to_string())?;

    let active_simd = cli.simd.resolve();
    eprintln!(
        "Device: {}, SIMD: {} (requested: {}), threads: {}",
        match cli.device {
            DeviceMode::Cpu => "cpu",
            DeviceMode::Gpu => "cuda",
        },
        level_name(active_simd),
        match cli.simd {
            SimdMode::Auto => "auto",
            SimdMode::Avx512 => "avx512",
            SimdMode::Avx2 => "avx2",
            SimdMode::Scalar => "scalar",
        },
        cli.thread_num
    );

    let need_grm_build = cli.make_grm_bin || cli.make_grm_gz;
    let need_any_action = need_grm_build || cli.pca.is_some() || cli.mlma;
    if !need_any_action {
        return Err("no analysis option specified (use --make-grm, --make-grm-gz, --pca, or --mlma)".to_string());
    }

    // Load CUDA library strictly on explicit --device gpu/cuda (0 libcuda hits on CPU default)
    let cuda = if cli.device == DeviceMode::Gpu {
        let cb = CudaBackend::load()?;
        eprintln!("CUDA backend loaded: {} ({})", cb.lib_path, cb.device_name);
        Some(cb)
    } else {
        None
    };

    // Load PLINK binary data when needed
    let plink = if need_grm_build || cli.mlma {
        let bfile = cli
            .bfile
            .as_deref()
            .ok_or_else(|| "missing --bfile option".to_string())?;
        let p = read_plink(bfile)?;
        eprintln!(
            "Read PLINK binary [{}]: {} individuals, {} SNPs.",
            bfile,
            p.fam.len(),
            p.bim.len()
        );
        Some(p)
    } else {
        None
    };

    // Obtain or build GRM
    let grm_data = if need_grm_build {
        let p = plink.as_ref().unwrap();
        let selected = select_snps(p, cli.autosome, cli.maf);
        eprintln!(
            "Computing GRM: {} samples, {} retained SNPs (autosome={}, maf>={})...",
            p.fam.len(),
            selected.len(),
            cli.autosome,
            cli.maf
        );
        let t_grm = Instant::now();
        let g = compute_grm(
            p,
            &selected,
            cli.thread_num,
            active_simd,
            cuda.as_ref(),
            cli.grm_v1_diag,
        )?;
        eprintln!(
            "GRM computation completed in {:.3} sec.",
            t_grm.elapsed().as_secs_f64()
        );
        if cli.make_grm_bin {
            write_grm_bin(out_prefix, &g)?;
            eprintln!("Saved GRM to [{}.grm.bin], [{}.grm.N.bin], [{}.grm.id].", out_prefix, out_prefix, out_prefix);
        }
        if cli.make_grm_gz {
            write_grm_gz(out_prefix, &g)?;
            eprintln!("Saved GRM to [{}.grm.gz], [{}.grm.id].", out_prefix, out_prefix);
        }
        Some(g)
    } else if let Some(ref grm_prefix) = cli.grm {
        let g = read_grm_bin(grm_prefix)?;
        eprintln!("Read GRM from [{}]: {} individuals.", grm_prefix, g.n);
        Some(g)
    } else {
        None
    };

    // Run PCA
    if let Some(k) = cli.pca {
        let g = grm_data
            .as_ref()
            .ok_or_else(|| "missing --grm (or --make-grm) for --pca".to_string())?;
        let t_pca = Instant::now();
        run_pca(g, k, out_prefix, cli.thread_num, active_simd)?;
        eprintln!(
            "PCA ({} PCs) completed in {:.3} sec -> [{}.eigenval], [{}.eigenvec].",
            k.min(g.n),
            t_pca.elapsed().as_secs_f64(),
            out_prefix,
            out_prefix
        );
    }

    // Run MLMA
    if cli.mlma {
        let p = plink.as_ref().unwrap();
        let g = grm_data
            .as_ref()
            .ok_or_else(|| "missing --grm (or --make-grm) for --mlma".to_string())?;
        let pheno_path = cli
            .pheno
            .as_deref()
            .ok_or_else(|| "missing --pheno option for --mlma".to_string())?;
        let t_mlma = Instant::now();
        let res = run_mlma(
            p,
            g,
            pheno_path,
            cli.mpheno,
            cli.maf,
            cli.autosome,
            out_prefix,
            cli.thread_num,
            active_simd,
        )?;
        eprintln!(
            "MLMA completed in {:.3} sec ({} samples, {} SNPs, Vg={:.6}, Ve={:.6}, h2={:.4}, logL={:.4}) -> [{}.mlma].",
            t_mlma.elapsed().as_secs_f64(),
            res.n_common,
            res.n_snps,
            res.vg,
            res.ve,
            res.h2,
            res.logl_reml,
            out_prefix
        );
    }

    eprintln!(
        "Overall computational time: {:.3} sec.",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match parse_args(&args) {
        Ok(cli) => {
            if let Err(err) = run(&cli) {
                eprintln!("Error: {}", err);
                process::exit(1);
            }
        }
        Err(err) => {
            eprintln!("Error: {}", err);
            process::exit(1);
        }
    }
}
