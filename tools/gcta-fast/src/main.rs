mod cuda;
mod grm;
mod linalg;
mod mlma;
mod pca;
mod plink;
mod simd;

use crate::cuda::CudaBackend;
use crate::grm::{compute_grm, read_grm_bin, select_snps_par, write_grm_bin, write_grm_gz};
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
        let selected = select_snps_par(p, cli.autosome, cli.maf, cli.thread_num);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grm::{compute_grm, select_snps, select_snps_par};
    use crate::linalg::syev_desc_par;
    use crate::plink::{bed_row_dosage_stats, decode_a1_dosage, BimEntry, FamEntry, PlinkData};
    use crate::simd::{gemm_nt_f64, syrk_block_f64, SIMD_AUTO, SIMD_SCALAR};
    use std::fs;
    use std::io::Write;

    fn make_synthetic_plink(n: usize, m: usize, with_missing: bool) -> PlinkData {
        let bps = (n + 3) / 4;
        let fam = (0..n)
            .map(|i| FamEntry {
                fid: format!("F{}", i),
                iid: format!("I{}", i),
            })
            .collect();
        let bim = (0..m)
            .map(|j| BimEntry {
                chr: format!("{}", (j % 22) + 1),
                snp: format!("rs{}", j),
                bp: format!("{}", (j + 1) * 100),
                a1: "A".to_string(),
                a2: "G".to_string(),
                is_autosome: true,
            })
            .collect();
        let mut bed_data = vec![0u8; m * bps];
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for j in 0..m {
            for i in 0..n {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let r = ((state >> 32) % 100) as u8;
                let code = if with_missing && r < 5 {
                    1u8
                } else if r < 35 {
                    0u8
                } else if r < 70 {
                    2u8
                } else {
                    3u8
                };
                bed_data[j * bps + (i >> 2)] |= code << ((i & 3) * 2);
            }
        }
        PlinkData {
            fam,
            bim,
            bed_bytes_per_snp: bps,
            bed_data,
        }
    }

    #[test]
    fn test_bed_row_dosage_stats_matches_scalar() {
        for n in [1usize, 2, 3, 4, 5, 7, 16, 17, 63, 64, 65] {
            let plink = make_synthetic_plink(n, 8, true);
            for m in 0..8 {
                let row = &plink.bed_data[m * plink.bed_bytes_per_snp..(m + 1) * plink.bed_bytes_per_snp];
                let (s_lut, c_lut) = bed_row_dosage_stats(row, n);
                let mut s_ref = 0u64;
                let mut c_ref = 0u64;
                for i in 0..n {
                    let code = (row[i >> 2] >> ((i & 3) * 2)) & 0x03;
                    if code != 1 {
                        s_ref += decode_a1_dosage(code) as u64;
                        c_ref += 1;
                    }
                }
                assert_eq!((s_lut, c_lut), (s_ref, c_ref), "n={n} m={m}");
            }
        }
    }

    #[test]
    fn test_syrk_and_gemm_4x3_bit_exact_with_scalar() {
        // Test both k <= 256 (single L1 pass) and k > 256 (K-blocked L1 pass) + non-multiples of 4/3
        for &k in &[16usize, 256, 320] {
            let m_rows = 29usize;
            let n_cols = 23usize;
            let a: Vec<f64> = (0..m_rows * k)
                .map(|idx| ((idx as f64 * 0.37).sin()) * 1.25)
                .collect();
            let b: Vec<f64> = (0..n_cols * k)
                .map(|idx| ((idx as f64 * 0.53).cos()) * 0.75)
                .collect();

            let mut c_syrk_scalar = vec![0.0f64; m_rows * m_rows];
            let mut c_syrk_auto = vec![0.0f64; m_rows * m_rows];
            syrk_block_f64(&a, k, k, 0, m_rows, 0, m_rows, &mut c_syrk_scalar, m_rows, SIMD_SCALAR);
            syrk_block_f64(&a, k, k, 0, m_rows, 0, m_rows, &mut c_syrk_auto, m_rows, SIMD_AUTO);
            for idx in 0..c_syrk_scalar.len() {
                assert_eq!(
                    c_syrk_scalar[idx].to_bits(),
                    c_syrk_auto[idx].to_bits(),
                    "syrk mismatch at k={k} idx={idx}"
                );
            }

            let mut c_gemm_scalar = vec![0.0f64; m_rows * n_cols];
            let mut c_gemm_auto = vec![0.0f64; m_rows * n_cols];
            gemm_nt_f64(&a, k, &b, k, m_rows, n_cols, k, &mut c_gemm_scalar, n_cols, SIMD_SCALAR);
            gemm_nt_f64(&a, k, &b, k, m_rows, n_cols, k, &mut c_gemm_auto, n_cols, SIMD_AUTO);
            for idx in 0..c_gemm_scalar.len() {
                assert_eq!(
                    c_gemm_scalar[idx].to_bits(),
                    c_gemm_auto[idx].to_bits(),
                    "gemm mismatch at k={k} idx={idx}"
                );
            }
        }
    }

    #[test]
    fn test_grm_1t_vs_4t_and_scalar_bit_exact() {
        for &(with_missing, grm_v1_diag) in &[(false, true), (true, true), (true, false)] {
            let plink = make_synthetic_plink(73, 300, with_missing);
            let sel_1 = select_snps(&plink, true, 0.01);
            let sel_4 = select_snps_par(&plink, true, 0.01, 4);
            assert_eq!(sel_1.len(), sel_4.len());
            for (a, b) in sel_1.iter().zip(sel_4.iter()) {
                assert_eq!(a.0, b.0);
                assert_eq!(a.1.to_bits(), b.1.to_bits());
                assert_eq!(a.2.to_bits(), b.2.to_bits());
            }

            let g1 = compute_grm(&plink, &sel_1, 1, SIMD_SCALAR, None, grm_v1_diag).unwrap();
            let g4 = compute_grm(&plink, &sel_4, 4, SIMD_AUTO, None, grm_v1_diag).unwrap();
            assert_eq!(g1.grm.len(), g4.grm.len());
            for i in 0..g1.grm.len() {
                assert_eq!(g1.grm[i].to_bits(), g4.grm[i].to_bits(), "grm idx={i}");
                assert_eq!(g1.counts[i].to_bits(), g4.counts[i].to_bits(), "cnt idx={i}");
            }
        }
    }

    #[test]
    fn test_syev_tql2_batched_1t_vs_4t_bit_exact() {
        let n = 136usize; // >= 128 to exercise parallel tred2 + Q + batched tql2
        let mut a = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = if i == j {
                    2.0 + (i as f64) * 0.01
                } else {
                    (((i * 31 + j * 17) as f64).sin()) * 0.15
                };
                a[i * n + j] = v;
                a[j * n + i] = v;
            }
        }
        let (ev1, q1) = syev_desc_par(&a, n, 1, SIMD_AUTO);
        let (ev4, q4) = syev_desc_par(&a, n, 4, SIMD_AUTO);
        for i in 0..n {
            assert_eq!(ev1[i].to_bits(), ev4[i].to_bits(), "eval {i}");
        }
        for i in 0..q1.len() {
            assert_eq!(q1[i].to_bits(), q4[i].to_bits(), "evec {i}");
        }
    }

    #[test]
    fn test_mlma_1t_vs_4t_bit_exact() {
        let plink = make_synthetic_plink(73, 300, true);
        let sel = select_snps_par(&plink, false, 0.01, 4);
        let grm = compute_grm(&plink, &sel, 4, SIMD_AUTO, None, true).unwrap();

        let dir = std::env::temp_dir().join(format!("gcta_test_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let pheno_path = dir.join("p.phen");
        {
            let mut f = fs::File::create(&pheno_path).unwrap();
            for (i, fam) in plink.fam.iter().enumerate() {
                writeln!(f, "{} {} {:.6}", fam.fid, fam.iid, (i as f64 * 0.17).sin()).unwrap();
            }
        }
        let out1 = dir.join("m1");
        let out4 = dir.join("m4");
        let r1 = run_mlma(
            &plink,
            &grm,
            pheno_path.to_str().unwrap(),
            1,
            0.01,
            false,
            out1.to_str().unwrap(),
            1,
            SIMD_SCALAR,
        )
        .unwrap();
        let r4 = run_mlma(
            &plink,
            &grm,
            pheno_path.to_str().unwrap(),
            1,
            0.01,
            false,
            out4.to_str().unwrap(),
            4,
            SIMD_AUTO,
        )
        .unwrap();
        assert_eq!(r1.n_snps, r4.n_snps);
        let b1 = fs::read(format!("{}.mlma", out1.display())).unwrap();
        let b4 = fs::read(format!("{}.mlma", out4.display())).unwrap();
        assert_eq!(b1, b4, "mlma 1t scalar vs 4t auto output mismatch");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_truncated_bed_fails_closed() {
        let dir = std::env::temp_dir().join(format!("gcta_trunc_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let pfx = dir.join("bad");
        fs::write(format!("{}.fam", pfx.display()), "F1 I1 0 0 1 -9\nF2 I2 0 0 1 -9\n").unwrap();
        fs::write(format!("{}.bim", pfx.display()), "1 rs1 0 100 A G\n1 rs2 0 200 A G\n").unwrap();
        // Valid 3-byte magic + only 1 payload byte (needs 2)
        fs::write(format!("{}.bed", pfx.display()), [0x6c, 0x1b, 0x01, 0x00]).unwrap();
        let err = read_plink(pfx.to_str().unwrap()).err().expect("must fail on truncated BED");
        assert!(err.contains("truncated BED"), "unexpected err: {err}");
        let _ = fs::remove_dir_all(&dir);
    }
}
