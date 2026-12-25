use crate::io::{
    open_output_writer, parse_msa_datasets, write_dist_matrix, write_similarity_table, MenuReader,
    MsaDataset,
};
use crate::prot_models::{
    build_categories_model, build_jtt_model, build_pam_model, build_pmb_model, ProteinEigenModel,
};
use crate::simd::{prot_pair_counts_210, prot_pair_match_valid};
use rayon::prelude::*;
use std::fs;
use std::io::{self, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProtModelKind {
    Jtt,
    Pmb,
    Pam,
    Kimura,
    Similarity,
    Categories,
}

impl ProtModelKind {
    fn next(self) -> Self {
        match self {
            Self::Jtt => Self::Pmb,
            Self::Pmb => Self::Pam,
            Self::Pam => Self::Kimura,
            Self::Kimura => Self::Similarity,
            Self::Similarity => Self::Categories,
            Self::Categories => Self::Jtt,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Jtt => "Jones-Taylor-Thornton matrix",
            Self::Pmb => "Henikoff/Tillier PMB matrix",
            Self::Pam => "Dayhoff PAM matrix",
            Self::Kimura => "Kimura formula",
            Self::Similarity => "Similarity table",
            Self::Categories => "Categories model",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ProtDistConfig {
    pub input_path: String,
    pub output_path: String,
    pub model: ProtModelKind,
    pub gamma_mode: u8, // 0=No, 1=Yes
    pub gamma_cv: f64,
    pub lower_triangular: bool,
    pub num_datasets: usize,
    pub interleaved: bool,
    pub print_data: bool,
    pub print_progress: bool,
    pub interactive: bool,
}

impl Default for ProtDistConfig {
    fn default() -> Self {
        Self {
            input_path: "infile".to_string(),
            output_path: "outfile".to_string(),
            model: ProtModelKind::Jtt,
            gamma_mode: 0,
            gamma_cv: 1.0,
            lower_triangular: false,
            num_datasets: 1,
            interleaved: true,
            print_data: false,
            print_progress: true,
            interactive: true,
        }
    }
}

pub fn print_help() {
    println!(
        "protdist-fast (phylip-fast 0.2.0) - SIMD + multi-threaded protein distance matrices\n\
         \n\
         Usage:\n\
           protdist-fast                       Interactive PHYLIP 3.697 stdin menu (reads infile)\n\
           protdist-fast [OPTIONS]             Non-interactive mode when I/O or model flags given\n\
         \n\
         Options:\n\
           -i, --input <FILE>      Input PHYLIP protein alignment (default: infile)\n\
           -o, --output <FILE>     Output distance matrix (default: outfile)\n\
           -t, --threads <N>       Number of worker threads\n\
               --model <M>         jtt (default), pmb, pam, kimura, sim, categories\n\
               --gamma-cv <CV>     Gamma rate variation coefficient of variation (1/sqrt(alpha))\n\
               --lower             Write lower-triangular distance matrix\n\
               --sequential        Input sequences are sequential (default: interleaved)\n\
               --datasets <M>      Number of datasets in input file (default: 1)\n\
           -y, --non-interactive   Skip interactive menu\n\
           -h, --help              Show this help\n\
           -V, --version           Show version"
    );
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut cfg = ProtDistConfig::default();
    let mut i = 0;
    let mut explicit_cli = false;

    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "-V" | "--version" => {
                println!("phylip-fast 0.2.0 (protdist)");
                return Ok(());
            }
            "-i" | "--input" => {
                i += 1;
                cfg.input_path = args.get(i).ok_or("missing value for --input")?.clone();
                explicit_cli = true;
            }
            "-o" | "--output" => {
                i += 1;
                cfg.output_path = args.get(i).ok_or("missing value for --output")?.clone();
                explicit_cli = true;
            }
            "-t" | "--threads" => {
                i += 1;
                let _ = args.get(i).ok_or("missing value for --threads")?;
            }
            "--model" => {
                i += 1;
                let m = args.get(i).ok_or("missing value for --model")?.to_ascii_lowercase();
                cfg.model = match m.as_str() {
                    "jtt" => ProtModelKind::Jtt,
                    "pmb" => ProtModelKind::Pmb,
                    "pam" | "dayhoff" => ProtModelKind::Pam,
                    "kimura" | "kim" => ProtModelKind::Kimura,
                    "sim" | "similarity" => ProtModelKind::Similarity,
                    "cat" | "categories" => ProtModelKind::Categories,
                    _ => return Err(format!("unknown protdist model '{}'", m)),
                };
                explicit_cli = true;
            }
            "--gamma-cv" => {
                i += 1;
                cfg.gamma_cv = args
                    .get(i)
                    .ok_or("missing value for --gamma-cv")?
                    .parse()
                    .map_err(|_| "invalid --gamma-cv")?;
                if cfg.gamma_cv <= 0.0 {
                    return Err("--gamma-cv must be positive".to_string());
                }
                cfg.gamma_mode = 1;
                explicit_cli = true;
            }
            "--lower" => {
                cfg.lower_triangular = true;
                explicit_cli = true;
            }
            "--sequential" => {
                cfg.interleaved = false;
                explicit_cli = true;
            }
            "--datasets" => {
                i += 1;
                cfg.num_datasets = args
                    .get(i)
                    .ok_or("missing value for --datasets")?
                    .parse()
                    .map_err(|_| "invalid --datasets")?;
                if cfg.num_datasets == 0 {
                    return Err("--datasets must be >= 1".to_string());
                }
                explicit_cli = true;
            }
            "-y" | "--non-interactive" => {
                explicit_cli = true;
            }
            other => return Err(format!("unknown option for protdist: {}", other)),
        }
        i += 1;
    }

    cfg.interactive = !explicit_cli;

    let raw_data = fs::read(&cfg.input_path)
        .map_err(|e| format!("cannot open input file '{}': {}", cfg.input_path, e))?;
    if raw_data.is_empty() {
        return Err(format!("input file '{}' is empty", cfg.input_path));
    }

    let mut menu = if cfg.interactive {
        Some(MenuReader::new())
    } else {
        None
    };

    let (mut out_writer, out_path) =
        open_output_writer("protdist", &cfg.output_path, cfg.interactive, menu.as_mut())?;

    if cfg.interactive {
        let m = menu.as_mut().unwrap();
        loop {
            print_menu(&cfg);
            let line = m.read_line_trimmed()?;
            let ch = line.chars().next().unwrap_or('\0').to_ascii_uppercase();
            match ch {
                'Y' => break,
                'P' => cfg.model = cfg.model.next(),
                'G' => cfg.gamma_mode = if cfg.gamma_mode == 0 { 1 } else { 0 },
                'L' => cfg.lower_triangular = !cfg.lower_triangular,
                'C' | 'W' | 'U' | 'A' | 'E' | 'T' | 'F' | '0' => {}
                'M' => {
                    if cfg.num_datasets > 1 {
                        cfg.num_datasets = 1;
                    } else {
                        println!("Multiple data sets or multiple weights? (type D or W)");
                        let _ = io::stdout().flush();
                        let _dw = m.read_line_trimmed()?;
                        cfg.num_datasets = m.read_usize("How many data sets?")?;
                    }
                }
                'I' => cfg.interleaved = !cfg.interleaved,
                '1' => cfg.print_data = !cfg.print_data,
                '2' => cfg.print_progress = !cfg.print_progress,
                _ => return Err(format!("invalid menu option '{}'", line)),
            }
        }
        if cfg.gamma_mode >= 1
            && matches!(
                cfg.model,
                ProtModelKind::Jtt
                    | ProtModelKind::Pmb
                    | ProtModelKind::Pam
                    | ProtModelKind::Categories
            )
        {
            let cv = m.read_f64(
                "\nCoefficient of variation of substitution rate among sites (must be positive)\n \
                 In gamma distribution parameters, this is 1/(square root of alpha)",
            )?;
            if cv <= 0.0 {
                return Err("gamma CV must be positive".to_string());
            }
            cfg.gamma_cv = cv;
        }
    }

    let datasets = parse_msa_datasets(&raw_data, cfg.interleaved, cfg.num_datasets)?;

    // Build precomputed eigensystem once for all datasets
    let eigen_model: Option<ProteinEigenModel> = match cfg.model {
        ProtModelKind::Jtt => Some(build_jtt_model()),
        ProtModelKind::Pmb => Some(build_pmb_model()),
        ProtModelKind::Pam => Some(build_pam_model()),
        ProtModelKind::Categories => Some(build_categories_model()),
        ProtModelKind::Kimura | ProtModelKind::Similarity => None,
    };

    if datasets.len() > 1 {
        let bufs: Vec<Vec<u8>> = datasets
            .par_iter()
            .map(|ds| {
                let mat = compute_protdist_matrix(ds, &cfg, eigen_model.as_ref(), false);
                let mut buf = Vec::with_capacity(ds.ntaxa * ds.ntaxa * 11);
                if cfg.model == ProtModelKind::Similarity {
                    let _ = write_similarity_table(&mut buf, &ds.names, &mat, true);
                } else {
                    let _ = write_dist_matrix(&mut buf, &ds.names, &mat, cfg.lower_triangular, true);
                }
                buf
            })
            .collect();
        for buf in &bufs {
            out_writer.write_all(buf).map_err(|e| e.to_string())?;
        }
    } else {
        let ds = &datasets[0];
        let mat = compute_protdist_matrix(ds, &cfg, eigen_model.as_ref(), true);
        if cfg.model == ProtModelKind::Similarity {
            write_similarity_table(&mut out_writer, &ds.names, &mat, true)
                .map_err(|e| e.to_string())?;
        } else {
            write_dist_matrix(&mut out_writer, &ds.names, &mat, cfg.lower_triangular, true)
                .map_err(|e| e.to_string())?;
        }
    }

    out_writer.flush().map_err(|e| e.to_string())?;
    if cfg.print_progress {
        println!("\nOutput written to file \"{}\"\n\nDone.\n", out_path);
    }

    Ok(())
}

fn print_menu(cfg: &ProtDistConfig) {
    println!("\nProtein distance algorithm, version 3.697\n");
    println!("Settings for this run:");
    println!(
        "  P  Use JTT, PMB, PAM, Kimura, categories model?  {}",
        cfg.model.label()
    );
    println!(
        "  G  Gamma distribution of rates among positions?  {}",
        if cfg.gamma_mode > 0 { "Yes" } else { "No" }
    );
    println!("  C           One category of substitution rates?  Yes");
    println!("  W                    Use weights for positions?  No");
    println!(
        "  M                   Analyze multiple data sets?  {}",
        if cfg.num_datasets > 1 {
            format!("Yes, {:2} data sets", cfg.num_datasets)
        } else {
            "No".to_string()
        }
    );
    println!(
        "  I                  Input sequences interleaved?  {}",
        if cfg.interleaved { "Yes" } else { "No, sequential" }
    );
    println!("  0                 Terminal type (IBM PC, ANSI)?  ANSI");
    println!(
        "  1            Print out the data at start of run  {}",
        if cfg.print_data { "Yes" } else { "No" }
    );
    println!(
        "  2          Print indications of progress of run  {}",
        if cfg.print_progress { "Yes" } else { "No" }
    );
    println!("\nAre these settings correct? (type Y or the letter for one to change)");
    let _ = io::stdout().flush();
}

/// Encode amino acid byte in canonical PAML order `ARNDCQEGHILKMFPSTWYV` (0..19), 20 for gap/X/other.
#[inline]
fn encode_aa(b: u8) -> u8 {
    match b {
        b'A' => 0,
        b'R' => 1,
        b'N' => 2,
        b'D' => 3,
        b'C' => 4,
        b'Q' => 5,
        b'E' => 6,
        b'G' => 7,
        b'H' => 8,
        b'I' => 9,
        b'L' => 10,
        b'K' => 11,
        b'M' => 12,
        b'F' => 13,
        b'P' => 14,
        b'S' => 15,
        b'T' => 16,
        b'W' => 17,
        b'Y' => 18,
        b'V' => 19,
        _ => 20,
    }
}

fn solve_prot_ml(
    model: &ProteinEigenModel,
    counts_210: &[u32; 210],
    valid: u32,
    matches: u32,
    alpha: Option<f64>,
) -> f64 {
    if valid == 0 {
        return -1.0;
    }
    if matches == valid {
        return 0.000010;
    }

    // Extract sparse nonzero compact upper-triangular pairs (idx_210, count_f64)
    let mut nz_idx = [0u16; 210];
    let mut nz_cnt = [0.0f64; 210];
    let mut nnz = 0usize;
    for (idx, &v) in counts_210.iter().enumerate() {
        if v > 0 {
            nz_idx[nnz] = idx as u16;
            nz_cnt[nnz] = v as f64;
            nnz += 1;
        }
    }

    let p_diff = (valid - matches) as f64 / valid as f64;
    let kim_arg = 1.0 - p_diff - 0.2 * p_diff * p_diff;
    let mut t = if kim_arg > 0.05 {
        (-kim_arg.ln()).clamp(1e-5, 4.0)
    } else {
        2.0
    };

    let evals = &model.evals;
    let weights = &model.weights;

    let mut lo = 1e-6f64;
    let mut hi = 25.0f64;

    let mut e0 = [0.0f64; 20];
    let mut e1 = [0.0f64; 20];
    let mut e2 = [0.0f64; 20];

    for _ in 0..30 {
        if let Some(a) = alpha {
            let inv_a = 1.0 / a;
            for k in 0..20 {
                let lam = evals[k];
                let base = (1.0 - lam * t * inv_a).max(1e-300);
                let pow = base.powf(-a);
                e0[k] = pow;
                e1[k] = lam * pow / base;
                e2[k] = lam * lam * (1.0 + inv_a) * pow / (base * base);
            }
        } else {
            for k in 0..20 {
                let lam = evals[k];
                let ex = (lam * t).exp();
                e0[k] = ex;
                e1[k] = lam * ex;
                e2[k] = lam * lam * ex;
            }
        }

        let mut g1 = 0.0f64;
        let mut g2 = 0.0f64;

        for m in 0..nnz {
            let w_row = &weights[nz_idx[m] as usize];
            let mut p0_0 = 0.0f64;
            let mut p0_1 = 0.0f64;
            let mut p0_2 = 0.0f64;
            let mut p0_3 = 0.0f64;
            let mut p1_0 = 0.0f64;
            let mut p1_1 = 0.0f64;
            let mut p1_2 = 0.0f64;
            let mut p1_3 = 0.0f64;
            let mut p2_0 = 0.0f64;
            let mut p2_1 = 0.0f64;
            let mut p2_2 = 0.0f64;
            let mut p2_3 = 0.0f64;
            let mut k = 0usize;
            while k < 20 {
                let w0 = w_row[k];
                let w1 = w_row[k + 1];
                let w2 = w_row[k + 2];
                let w3 = w_row[k + 3];
                p0_0 += w0 * e0[k];
                p0_1 += w1 * e0[k + 1];
                p0_2 += w2 * e0[k + 2];
                p0_3 += w3 * e0[k + 3];
                p1_0 += w0 * e1[k];
                p1_1 += w1 * e1[k + 1];
                p1_2 += w2 * e1[k + 2];
                p1_3 += w3 * e1[k + 3];
                p2_0 += w0 * e2[k];
                p2_1 += w1 * e2[k + 1];
                p2_2 += w2 * e2[k + 2];
                p2_3 += w3 * e2[k + 3];
                k += 4;
            }
            let p0 = ((p0_0 + p0_1) + (p0_2 + p0_3)).max(1e-300);
            let p1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            let p2 = (p2_0 + p2_1) + (p2_2 + p2_3);
            let ratio = p1 / p0;
            let cnt = nz_cnt[m];
            g1 += cnt * ratio;
            g2 += cnt * (p2 / p0 - ratio * ratio);
        }

        if g1 > 0.0 {
            lo = lo.max(t);
        } else {
            hi = hi.min(t);
        }
        if g1.abs() < 1e-10 || (hi - lo) < 1e-10 {
            break;
        }
        let next_t = if g2 < -1e-15 {
            let cand = t - g1 / g2;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next_t - t).abs() < 1e-10 {
            t = next_t;
            break;
        }
        t = next_t;
    }

    t
}

fn compute_protdist_matrix(
    ds: &MsaDataset,
    cfg: &ProtDistConfig,
    eigen_model: Option<&ProteinEigenModel>,
    allow_par: bool,
) -> Vec<f64> {
    let n = ds.ntaxa;
    let encoded: Vec<Vec<u8>> = ds
        .seqs
        .iter()
        .map(|s| s.iter().map(|&b| encode_aa(b)).collect())
        .collect();

    let alpha = if cfg.gamma_mode > 0 {
        Some(1.0 / (cfg.gamma_cv * cfg.gamma_cv))
    } else {
        None
    };

    let eval_row = |i: usize| -> Vec<f64> {
        let mut row = Vec::with_capacity(n - 1 - i);
        let ei = &encoded[i];
        for j in (i + 1)..n {
            let ej = &encoded[j];
            let v = match cfg.model {
                ProtModelKind::Kimura => {
                    let (matches, valid) = prot_pair_match_valid(ei, ej);
                    if valid == 0 {
                        -1.0
                    } else if matches == valid {
                        0.0
                    } else {
                        let p = (valid - matches) as f64 / valid as f64;
                        let arg = 1.0 - p - 0.2 * p * p;
                        if arg <= 0.0 {
                            -1.0
                        } else {
                            -arg.ln()
                        }
                    }
                }
                ProtModelKind::Similarity => {
                    let (matches, valid) = prot_pair_match_valid(ei, ej);
                    if valid == 0 {
                        0.0
                    } else {
                        matches as f64 / valid as f64
                    }
                }
                ProtModelKind::Jtt
                | ProtModelKind::Pmb
                | ProtModelKind::Pam
                | ProtModelKind::Categories => {
                    let model = eigen_model.unwrap();
                    let (counts, valid, matches) = prot_pair_counts_210(ei, ej);
                    solve_prot_ml(model, &counts, valid, matches, alpha)
                }
            };
            row.push(v);
        }
        row
    };

    let rows: Vec<Vec<f64>> = if allow_par {
        (0..n).into_par_iter().map(eval_row).collect()
    } else {
        (0..n).map(eval_row).collect()
    };

    let mut mat = vec![0.0f64; n * n];
    if cfg.model == ProtModelKind::Similarity {
        for i in 0..n {
            mat[i * n + i] = 1.0;
        }
    }
    for (i, row) in rows.iter().enumerate() {
        for (off, &v) in row.iter().enumerate() {
            let j = i + 1 + off;
            mat[i * n + j] = v;
            mat[j * n + i] = v;
        }
    }
    mat
}
