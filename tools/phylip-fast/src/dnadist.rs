use crate::io::{
    open_output_writer, parse_msa_datasets, write_dist_matrix_upper, write_similarity_table_upper,
    DistDataset, MenuReader, MsaDataset,
};
use crate::simd::{detect_simd, dna_pair_counts_4x4, dna_pair_counts_7_with_level};
use rayon::prelude::*;
use std::fs;
use std::io::{self, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DnaModel {
    F84,
    Kimura,
    JukesCantor,
    LogDet,
    Similarity,
}

impl DnaModel {
    fn next(self) -> Self {
        match self {
            Self::F84 => Self::Kimura,
            Self::Kimura => Self::JukesCantor,
            Self::JukesCantor => Self::LogDet,
            Self::LogDet => Self::Similarity,
            Self::Similarity => Self::F84,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::F84 => "F84",
            Self::Kimura => "Kimura 2-parameter",
            Self::JukesCantor => "Jukes-Cantor",
            Self::LogDet => "LogDet",
            Self::Similarity => "Similarity table",
        }
    }
}

#[derive(Clone, Debug)]
pub struct DnaDistConfig {
    pub input_path: String,
    pub output_path: String,
    pub model: DnaModel,
    pub gamma_mode: u8, // 0=No, 1=Yes, 2=Gamma+Invariant
    pub gamma_cv: f64,
    pub invar_frac: f64,
    pub ttratio: f64,
    pub empirical_freqs: bool,
    pub user_freqs: [f64; 4],
    pub lower_triangular: bool,
    pub num_datasets: usize,
    pub interleaved: bool,
    pub print_data: bool,
    pub print_progress: bool,
    pub interactive: bool,
}

impl Default for DnaDistConfig {
    fn default() -> Self {
        Self {
            input_path: "infile".to_string(),
            output_path: "outfile".to_string(),
            model: DnaModel::F84,
            gamma_mode: 0,
            gamma_cv: 1.0,
            invar_frac: 0.0,
            ttratio: 2.0,
            empirical_freqs: true,
            user_freqs: [0.25; 4],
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
        "dnadist-fast (phylip-fast 0.2.0) - SIMD + multi-threaded DNA distance matrices\n\
         \n\
         Usage:\n\
           dnadist-fast                        Interactive PHYLIP 3.697 stdin menu (reads infile)\n\
           dnadist-fast [OPTIONS]              Non-interactive mode when I/O or model flags given\n\
         \n\
         Options:\n\
           -i, --input <FILE>      Input PHYLIP DNA alignment (default: infile)\n\
           -o, --output <FILE>     Output distance matrix (default: outfile)\n\
           -t, --threads <N>       Number of worker threads\n\
               --model <M>         f84 (default), k2p, jc, logdet, sim\n\
               --ttratio <R>       Transition/transversion ratio (default: 2.0)\n\
               --gamma-cv <CV>     Gamma rate variation coefficient of variation (1/sqrt(alpha))\n\
               --freqs <A,C,G,T>   User base frequencies (comma-separated)\n\
               --lower             Write lower-triangular distance matrix\n\
               --sequential        Input sequences are sequential (default: interleaved)\n\
               --datasets <M>      Number of datasets in input file (default: 1)\n\
           -y, --non-interactive   Skip interactive menu\n\
           -h, --help              Show this help\n\
           -V, --version           Show version"
    );
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut cfg = DnaDistConfig::default();
    let mut i = 0;
    let mut explicit_cli = false;

    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "-V" | "--version" => {
                println!("phylip-fast 0.2.0 (dnadist)");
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
                    "f84" => DnaModel::F84,
                    "k2p" | "kimura" => DnaModel::Kimura,
                    "jc" | "jc69" | "jukes-cantor" => DnaModel::JukesCantor,
                    "logdet" => DnaModel::LogDet,
                    "sim" | "similarity" => DnaModel::Similarity,
                    _ => return Err(format!("unknown dnadist model '{}'", m)),
                };
                explicit_cli = true;
            }
            "--ttratio" => {
                i += 1;
                cfg.ttratio = args
                    .get(i)
                    .ok_or("missing value for --ttratio")?
                    .parse()
                    .map_err(|_| "invalid --ttratio")?;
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
            "--freqs" => {
                i += 1;
                let s = args.get(i).ok_or("missing value for --freqs")?;
                let parts: Vec<f64> = s
                    .split(|c| c == ',' || c == ' ')
                    .filter(|t| !t.is_empty())
                    .map(|t| t.parse::<f64>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "invalid --freqs values")?;
                if parts.len() != 4 {
                    return Err("--freqs requires 4 values (A,C,G,T)".to_string());
                }
                let sum: f64 = parts.iter().sum();
                if sum <= 0.0 {
                    return Err("--freqs must sum to a positive number".to_string());
                }
                cfg.user_freqs = [parts[0] / sum, parts[1] / sum, parts[2] / sum, parts[3] / sum];
                cfg.empirical_freqs = false;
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
            other => return Err(format!("unknown option for dnadist: {}", other)),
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
        open_output_writer("dnadist", &cfg.output_path, cfg.interactive, menu.as_mut())?;

    if cfg.interactive {
        let m = menu.as_mut().unwrap();
        loop {
            print_menu(&cfg);
            let line = m.read_line_trimmed()?;
            let ch = line.chars().next().unwrap_or('\0').to_ascii_uppercase();
            match ch {
                'Y' => break,
                'D' => cfg.model = cfg.model.next(),
                'G' => cfg.gamma_mode = (cfg.gamma_mode + 1) % 3,
                'T' => {
                    let v = m.read_f64("Transition/transversion ratio?")?;
                    if v <= 0.0 {
                        return Err("transition/transversion ratio must be positive".to_string());
                    }
                    cfg.ttratio = v;
                }
                'C' => {
                    // Rate categories toggle (single category supported cleanly)
                }
                'W' => {}
                'F' => {
                    cfg.empirical_freqs = !cfg.empirical_freqs;
                    if !cfg.empirical_freqs {
                        println!("Base frequencies for A, C, G, T/U (use blanks to separate)?");
                        let _ = io::stdout().flush();
                        let fline = m.read_line_trimmed()?;
                        let parts: Vec<f64> = fline
                            .split_whitespace()
                            .map(|t| t.parse::<f64>())
                            .collect::<Result<Vec<_>, _>>()
                            .map_err(|_| "invalid base frequencies")?;
                        if parts.len() != 4 {
                            return Err("expected 4 base frequencies for A C G T".to_string());
                        }
                        let sum: f64 = parts.iter().sum();
                        if sum <= 0.0 {
                            return Err("base frequencies must be positive".to_string());
                        }
                        cfg.user_freqs =
                            [parts[0] / sum, parts[1] / sum, parts[2] / sum, parts[3] / sum];
                    }
                }
                'L' => cfg.lower_triangular = !cfg.lower_triangular,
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
                '0' => {}
                '1' => cfg.print_data = !cfg.print_data,
                '2' => cfg.print_progress = !cfg.print_progress,
                _ => return Err(format!("invalid menu option '{}'", line)),
            }
        }
        if cfg.gamma_mode >= 1
            && matches!(
                cfg.model,
                DnaModel::F84 | DnaModel::Kimura | DnaModel::JukesCantor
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
            if cfg.gamma_mode == 2 {
                let inv = m.read_f64("Fraction of invariant sites?")?;
                cfg.invar_frac = inv.clamp(0.0, 0.999999);
            }
        }
    }

    let datasets = parse_msa_datasets(&raw_data, cfg.interleaved, cfg.num_datasets)?;
    drop(raw_data);

    if datasets.len() > 1 {
        let bufs: Vec<Vec<u8>> = datasets
            .par_iter()
            .map(|ds| {
                let upper = compute_dnadist_upper(ds, &cfg, false);
                let mut buf = Vec::with_capacity(ds.ntaxa * ds.ntaxa * 10);
                if cfg.model == DnaModel::Similarity {
                    let _ = write_similarity_table_upper(&mut buf, &ds.names, &upper, false);
                } else {
                    let _ = write_dist_matrix_upper(
                        &mut buf,
                        &ds.names,
                        &upper,
                        cfg.lower_triangular,
                        false,
                    );
                }
                buf
            })
            .collect();
        for buf in &bufs {
            out_writer.write_all(buf).map_err(|e| e.to_string())?;
        }
    } else {
        let ds = &datasets[0];
        let upper = compute_dnadist_upper(ds, &cfg, true);
        if cfg.model == DnaModel::Similarity {
            write_similarity_table_upper(&mut out_writer, &ds.names, &upper, false)
                .map_err(|e| e.to_string())?;
        } else {
            write_dist_matrix_upper(
                &mut out_writer,
                &ds.names,
                &upper,
                cfg.lower_triangular,
                false,
            )
            .map_err(|e| e.to_string())?;
        }
    }

    out_writer.flush().map_err(|e| e.to_string())?;
    if cfg.print_progress {
        println!("\nDistances written to file \"{}\"\n\nDone.\n", out_path);
    }

    Ok(())
}

fn print_menu(cfg: &DnaDistConfig) {
    println!("\nNucleic acid sequence Distance Matrix program, version 3.697\n");
    println!("Settings for this run:");
    println!(
        "  D  Distance (F84, Kimura, Jukes-Cantor, LogDet)?  {}",
        cfg.model.label()
    );
    println!(
        "  G          Gamma distributed rates across sites?  {}",
        match cfg.gamma_mode {
            0 => "No",
            1 => "Yes",
            _ => "Gamma+Invariant",
        }
    );
    println!(
        "  T                 Transition/transversion ratio?  {:.4}",
        cfg.ttratio
    );
    println!("  C            One category of substitution rates?  Yes");
    println!("  W                         Use weights for sites?  No");
    println!(
        "  F                Use empirical base frequencies?  {}",
        if cfg.empirical_freqs { "Yes" } else { "No" }
    );
    println!(
        "  L                       Form of distance matrix?  {}",
        if cfg.lower_triangular {
            "Lower-triangular"
        } else {
            "Square"
        }
    );
    println!(
        "  M                    Analyze multiple data sets?  {}",
        if cfg.num_datasets > 1 {
            format!("Yes, {} data sets", cfg.num_datasets)
        } else {
            "No".to_string()
        }
    );
    println!(
        "  I                   Input sequences interleaved?  {}",
        if cfg.interleaved { "Yes" } else { "No, sequential" }
    );
    println!("  0            Terminal type (IBM PC, ANSI, none)?  ANSI");
    println!(
        "  1             Print out the data at start of run  {}",
        if cfg.print_data { "Yes" } else { "No" }
    );
    println!(
        "  2           Print indications of progress of run  {}",
        if cfg.print_progress { "Yes" } else { "No" }
    );
    println!("\n  Y to accept these or type the letter for one to change");
    let _ = io::stdout().flush();
}

#[inline]
fn encode_dna_byte(b: u8) -> (u8, bool) {
    match b {
        b'A' => (0, false),
        b'C' => (1, false),
        b'G' => (2, false),
        b'T' | b'U' => (3, false),
        b'-' | b'?' | b'N' | b'X' | b'.' | b'O' => (4, false),
        _ => (4, true), // partial IUPAC ambiguity (R, Y, M, K, S, W, B, D, H, V)
    }
}

#[inline]
fn iupac_mask(b: u8) -> u8 {
    match b {
        b'A' => 0b0001,
        b'C' => 0b0010,
        b'G' => 0b0100,
        b'T' | b'U' => 0b1000,
        b'R' => 0b0101,
        b'Y' => 0b1010,
        b'M' => 0b0011,
        b'K' => 0b1100,
        b'S' => 0b0110,
        b'W' => 0b1001,
        b'H' => 0b1011,
        b'B' => 0b1110,
        b'V' => 0b0111,
        b'D' => 0b1101,
        _ => 0b1111,
    }
}

fn compute_empirical_freqs(ds: &MsaDataset, encoded: &[Vec<u8>], has_iupac: bool) -> [f64; 4] {
    let mut counts = [0.0f64; 4];
    for seq in encoded {
        for &b in seq {
            if b < 4 {
                counts[b as usize] += 1.0;
            }
        }
    }
    let mut sum: f64 = counts.iter().sum();
    if sum <= 0.0 {
        return [0.25; 4];
    }
    let mut pi = [
        counts[0] / sum,
        counts[1] / sum,
        counts[2] / sum,
        counts[3] / sum,
    ];
    if has_iupac {
        // PHYLIP iterative EM refinement when partial IUPAC ambiguities are present
        for _ in 0..20 {
            let mut next = [0.0f64; 4];
            for raw in &ds.seqs {
                for &ch in raw {
                    let m = iupac_mask(ch);
                    if m == 0b1111 {
                        continue;
                    }
                    let mut denom = 0.0;
                    for b in 0..4 {
                        if (m & (1 << b)) != 0 {
                            denom += pi[b];
                        }
                    }
                    if denom > 0.0 {
                        for b in 0..4 {
                            if (m & (1 << b)) != 0 {
                                next[b] += pi[b] / denom;
                            }
                        }
                    }
                }
            }
            sum = next.iter().sum();
            if sum > 0.0 {
                pi = [next[0] / sum, next[1] / sum, next[2] / sum, next[3] / sum];
            }
        }
    }
    // Clamp tiny zero frequencies to prevent division by zero in F84
    for x in &mut pi {
        if *x < 1e-12 {
            *x = 1e-12;
        }
    }
    let s: f64 = pi.iter().sum();
    [pi[0] / s, pi[1] / s, pi[2] / s, pi[3] / s]
}

#[derive(Clone, Copy)]
struct F84Params {
    pi: [f64; 4],
    pi_r: f64,
    pi_y: f64,
    u: f64,
    v: f64,
    alpha: Option<f64>,
    invar: f64,
}

impl F84Params {
    fn new(pi: [f64; 4], ttratio: f64, gamma_mode: u8, gamma_cv: f64, invar: f64) -> Self {
        let pi_r = pi[0] + pi[2];
        let pi_y = pi[1] + pi[3];
        let aa = pi[0] * pi[2] / pi_r + pi[1] * pi[3] / pi_y;
        let bb = pi[0] * pi[2] + pi[1] * pi[3];
        let cc = pi_r * pi_y;
        let v = 1.0 / (2.0 * (ttratio + 1.0) * cc);
        let u = (ttratio * cc - bb) / (2.0 * (ttratio + 1.0) * cc * aa);
        let alpha = if gamma_mode >= 1 {
            Some(1.0 / (gamma_cv * gamma_cv))
        } else {
            None
        };
        let inv = if gamma_mode == 2 { invar } else { 0.0 };
        Self {
            pi,
            pi_r,
            pi_y,
            u,
            v,
            alpha,
            invar: inv,
        }
    }

    #[inline]
    fn eval_e1_e2(&self, t: f64) -> (f64, f64, f64, f64, f64, f64) {
        // Returns (e1, e1', e1'', e2, e2', e2'')
        let uv = self.u + self.v;
        let v = self.v;
        if let Some(a) = self.alpha {
            let scale = 1.0 / (1.0 - self.invar);
            let ts = t * scale;
            let b1 = 1.0 + uv * ts / a;
            let b2 = 1.0 + v * ts / a;
            let e1 = b1.powf(-a);
            let e2 = b2.powf(-a);
            let c1 = uv * scale;
            let c2 = v * scale;
            let e1_p = -c1 * e1 / b1;
            let e2_p = -c2 * e2 / b2;
            let e1_pp = c1 * c1 * (1.0 + 1.0 / a) * e1 / (b1 * b1);
            let e2_pp = c2 * c2 * (1.0 + 1.0 / a) * e2 / (b2 * b2);
            (e1, e1_p, e1_pp, e2, e2_p, e2_pp)
        } else {
            let e1 = (-uv * t).exp();
            let e2 = (-v * t).exp();
            let e1_p = -uv * e1;
            let e2_p = -v * e2;
            let e1_pp = uv * uv * e1;
            let e2_pp = v * v * e2;
            (e1, e1_p, e1_pp, e2, e2_p, e2_pp)
        }
    }

    /// Solve 1D ML distance for F84 / K2P from the 7 folded site counts using Newton-Raphson.
    fn solve_ml_7(&self, c: &[u32; 7]) -> f64 {
        let same = c[0] + c[1] + c[2] + c[3];
        let ts = c[4] + c[5];
        let tv = c[6];
        let total = same + ts + tv;
        if total == 0 {
            return -1.0;
        }
        if ts == 0 && tv == 0 {
            return 0.0;
        }

        let cf = [
            c[0] as f64,
            c[1] as f64,
            c[2] as f64,
            c[3] as f64,
            c[4] as f64,
            c[5] as f64,
            c[6] as f64,
        ];

        // Analytical initial guess from JC/K2P
        let p_diff = (ts + tv) as f64 / total as f64;
        let mut t = if p_diff < 0.72 {
            (-0.75 * (1.0 - (4.0 / 3.0) * p_diff).ln()).max(1e-6)
        } else {
            1.5
        };

        let pi = self.pi;
        let inv_pir = 1.0 / self.pi_r;
        let inv_piy = 1.0 / self.pi_y;
        let f_inv = self.invar;
        let f_var = 1.0 - f_inv;

        let eval_derivs = |t_val: f64| -> (f64, f64) {
            let (e1, e1p, e1pp, e2, e2p, e2pp) = self.eval_e1_e2(t_val);
            let mut g1 = 0.0;
            let mut g2 = 0.0;

            // 4 identical-base terms: P_aa = f_inv + f_var * (e1 + (pi_a/pi_G)*(e2-e1) + pi_a*(1-e2))
            for a in 0..4 {
                let w = cf[a];
                if w == 0.0 {
                    continue;
                }
                let pig = if a == 0 || a == 2 { inv_pir } else { inv_piy };
                let r = pi[a] * pig;
                let c_e1 = 1.0 - r;
                let c_e2 = r - pi[a];
                let p = (f_inv + f_var * (c_e1 * e1 + c_e2 * e2 + pi[a])).max(1e-300);
                let dp = f_var * (c_e1 * e1p + c_e2 * e2p);
                let d2p = f_var * (c_e1 * e1pp + c_e2 * e2pp);
                let ratio = dp / p;
                g1 += w * ratio;
                g2 += w * (d2p / p - ratio * ratio);
            }

            // Purine transitions (A<->G): up to constant pi_b, factor is (e2 - e1)/pi_R + (1 - e2)
            if cf[4] > 0.0 {
                let c_e2 = inv_pir - 1.0;
                let p = (c_e2 * e2 - inv_pir * e1 + 1.0).max(1e-300);
                let dp = c_e2 * e2p - inv_pir * e1p;
                let d2p = c_e2 * e2pp - inv_pir * e1pp;
                let ratio = dp / p;
                g1 += cf[4] * ratio;
                g2 += cf[4] * (d2p / p - ratio * ratio);
            }

            // Pyrimidine transitions (C<->T)
            if cf[5] > 0.0 {
                let c_e2 = inv_piy - 1.0;
                let p = (c_e2 * e2 - inv_piy * e1 + 1.0).max(1e-300);
                let dp = c_e2 * e2p - inv_piy * e1p;
                let d2p = c_e2 * e2pp - inv_piy * e1pp;
                let ratio = dp / p;
                g1 += cf[5] * ratio;
                g2 += cf[5] * (d2p / p - ratio * ratio);
            }

            // Transversions: factor is (1 - e2)
            if cf[6] > 0.0 {
                let p = (1.0 - e2).max(1e-300);
                let dp = -e2p;
                let d2p = -e2pp;
                let ratio = dp / p;
                g1 += cf[6] * ratio;
                g2 += cf[6] * (d2p / p - ratio * ratio);
            }

            (g1, g2)
        };

        // Safeguarded Newton-Raphson with bracket fallback
        let mut lo = 1e-10f64;
        let mut hi = 100.0f64;
        for _ in 0..30 {
            let (g1, g2) = eval_derivs(t);
            if g1 > 0.0 {
                lo = lo.max(t);
            } else {
                hi = hi.min(t);
            }
            if g1.abs() < 1e-11 || (hi - lo) < 1e-11 {
                break;
            }
            let next_t = if g2 < -1e-15 {
                let step = -g1 / g2;
                let cand = t + step;
                if cand > lo && cand < hi {
                    cand
                } else {
                    0.5 * (lo + hi)
                }
            } else {
                0.5 * (lo + hi)
            };
            if (next_t - t).abs() < 1e-11 {
                t = next_t;
                break;
            }
            t = next_t;
        }
        if t >= 99.0 {
            -1.0
        } else {
            t
        }
    }

    /// Fallback 1D ML solver for pairs containing partial IUPAC ambiguities.
    fn solve_ml_iupac(&self, raw_a: &[u8], raw_b: &[u8]) -> f64 {
        let mut pairs: Vec<(u8, u8)> = Vec::with_capacity(raw_a.len());
        let mut any_diff = false;
        for (&ca, &cb) in raw_a.iter().zip(raw_b.iter()) {
            let ma = iupac_mask(ca);
            let mb = iupac_mask(cb);
            if ma == 0b1111 || mb == 0b1111 {
                continue;
            }
            if (ma & mb) == 0 {
                any_diff = true;
            }
            pairs.push((ma, mb));
        }
        if pairs.is_empty() {
            return -1.0;
        }
        if !any_diff && pairs.iter().all(|&(a, b)| a == b) {
            return 0.0;
        }
        let ll = |t: f64| -> f64 {
            let (e1, _, _, e2, _, _) = self.eval_e1_e2(t);
            let mut pmat = [[0.0f64; 4]; 4];
            let f_inv = self.invar;
            let f_var = 1.0 - f_inv;
            for a in 0..4 {
                let pig = if a == 0 || a == 2 {
                    self.pi_r
                } else {
                    self.pi_y
                };
                for b in 0..4 {
                    let base_p = if a == b {
                        f_inv
                            + f_var
                                * (e1
                                    + (self.pi[b] / pig) * (e2 - e1)
                                    + self.pi[b] * (1.0 - e2))
                    } else if (a == 0 || a == 2) == (b == 0 || b == 2) {
                        f_var * ((self.pi[b] / pig) * (e2 - e1) + self.pi[b] * (1.0 - e2))
                    } else {
                        f_var * self.pi[b] * (1.0 - e2)
                    };
                    pmat[a][b] = self.pi[a] * base_p;
                }
            }
            let mut sum = 0.0;
            for &(ma, mb) in &pairs {
                let mut p = 0.0;
                for a in 0..4 {
                    if (ma & (1 << a)) != 0 {
                        for b in 0..4 {
                            if (mb & (1 << b)) != 0 {
                                p += pmat[a][b];
                            }
                        }
                    }
                }
                sum += p.max(1e-300).ln();
            }
            sum
        };

        let mut lo = 1e-9f64;
        let mut hi = 10.0f64;
        for _ in 0..70 {
            let m1 = lo + (hi - lo) * 0.38196601125;
            let m2 = hi - (hi - lo) * 0.38196601125;
            if ll(m1) < ll(m2) {
                lo = m1;
            } else {
                hi = m2;
            }
        }
        0.5 * (lo + hi)
    }
}

#[inline]
fn det4(m: &[f64; 16]) -> f64 {
    let a = m[0];
    let b = m[1];
    let c = m[2];
    let d = m[3];
    let e = m[4];
    let f = m[5];
    let g = m[6];
    let h = m[7];
    let i = m[8];
    let j = m[9];
    let k = m[10];
    let l = m[11];
    let n = m[12];
    let o = m[13];
    let p = m[14];
    let q = m[15];

    let kp_lo = k * q - l * p;
    let jp_ln = j * q - l * o;
    let jo_kn = j * p - k * o;
    let ip_lm = i * q - l * n;
    let io_km = i * p - k * n;
    let in_jm = i * o - j * n;

    a * (f * kp_lo - g * jp_ln + h * jo_kn)
        - b * (e * kp_lo - g * ip_lm + h * io_km)
        + c * (e * jp_ln - f * ip_lm + h * in_jm)
        - d * (e * jo_kn - f * io_km + g * in_jm)
}

fn solve_logdet(c4x4: &[u32; 16]) -> f64 {
    let total: u32 = c4x4.iter().sum();
    if total == 0 {
        return -1.0;
    }
    let inv = 1.0 / (total as f64);
    let mut f = [0.0f64; 16];
    let mut r = [0.0f64; 4];
    let mut c = [0.0f64; 4];
    for i in 0..4 {
        for j in 0..4 {
            let v = c4x4[i * 4 + j] as f64 * inv;
            f[i * 4 + j] = v;
            r[i] += v;
            c[j] += v;
        }
    }
    let det = det4(&f);
    if det <= 0.0 || r.iter().any(|&x| x <= 0.0) || c.iter().any(|&x| x <= 0.0) {
        return -1.0;
    }
    let sum_ln_r: f64 = r.iter().map(|x| x.ln()).sum();
    let sum_ln_c: f64 = c.iter().map(|x| x.ln()).sum();
    let d = -0.25 * (det.ln() - 0.5 * sum_ln_r - 0.5 * sum_ln_c);
    if d.abs() < 1e-12 {
        0.0
    } else {
        d
    }
}

fn compute_dnadist_upper(ds: &MsaDataset, cfg: &DnaDistConfig, allow_par: bool) -> Vec<f64> {
    let n = ds.ntaxa;
    let simd = detect_simd();
    let mut encoded: Vec<Vec<u8>> = Vec::with_capacity(n);
    let mut seq_has_iupac = vec![false; n];
    let mut any_iupac = false;

    for (idx, seq) in ds.seqs.iter().enumerate() {
        let mut enc = Vec::with_capacity(seq.len());
        let mut hi = false;
        for &b in seq {
            let (e, amb) = encode_dna_byte(b);
            enc.push(e);
            if amb {
                hi = true;
            }
        }
        seq_has_iupac[idx] = hi;
        if hi {
            any_iupac = true;
        }
        encoded.push(enc);
    }

    let pi = match cfg.model {
        DnaModel::F84 => {
            if cfg.empirical_freqs {
                compute_empirical_freqs(ds, &encoded, any_iupac)
            } else {
                cfg.user_freqs
            }
        }
        _ => [0.25; 4],
    };

    let f84 = F84Params::new(pi, cfg.ttratio, cfg.gamma_mode, cfg.gamma_cv, cfg.invar_frac);
    let alpha = if cfg.gamma_mode >= 1 {
        Some(1.0 / (cfg.gamma_cv * cfg.gamma_cv))
    } else {
        None
    };

    let mut upper = vec![0.0f64; DistDataset::upper_len(n)];
    if n < 2 {
        return upper;
    }

    let eval_pair = |i: usize, j: usize| -> f64 {
        let ei = &encoded[i];
        let ej = &encoded[j];
        match cfg.model {
            DnaModel::F84 | DnaModel::Kimura => {
                if seq_has_iupac[i] || seq_has_iupac[j] {
                    f84.solve_ml_iupac(&ds.seqs[i], &ds.seqs[j])
                } else {
                    let counts = dna_pair_counts_7_with_level(simd, ei, ej);
                    f84.solve_ml_7(&counts)
                }
            }
            DnaModel::JukesCantor => {
                let c = dna_pair_counts_7_with_level(simd, ei, ej);
                let same = c[0] + c[1] + c[2] + c[3];
                let total = same + c[4] + c[5] + c[6];
                if total == 0 {
                    -1.0
                } else {
                    let p = (total - same) as f64 / total as f64;
                    let arg = 1.0 - (4.0 / 3.0) * p;
                    if arg <= 0.0 {
                        -1.0
                    } else if let Some(a) = alpha {
                        0.75 * a * (arg.powf(-1.0 / a) - 1.0)
                    } else {
                        -0.75 * arg.ln()
                    }
                }
            }
            DnaModel::LogDet => {
                let c4x4 = dna_pair_counts_4x4(ei, ej);
                solve_logdet(&c4x4)
            }
            DnaModel::Similarity => {
                let c = dna_pair_counts_7_with_level(simd, ei, ej);
                let same = c[0] + c[1] + c[2] + c[3];
                let total = same + c[4] + c[5] + c[6];
                if total == 0 {
                    0.0
                } else {
                    same as f64 / total as f64
                }
            }
        }
    };

    if allow_par && n >= 16 {
        #[derive(Clone, Copy)]
        struct SendPtr(*mut f64);
        // SAFETY: Each row `i` writes strictly to its disjoint slice in `upper`.
        unsafe impl Send for SendPtr {}
        unsafe impl Sync for SendPtr {}

        let ptr = SendPtr(upper.as_mut_ptr());
        let n_rows = n - 1;
        let half = n_rows.div_ceil(2);
        (0..half).into_par_iter().for_each(|k| {
            let p = ptr;
            let base = p.0;
            let rows = [k, n_rows - 1 - k];
            let rcnt = if rows[0] == rows[1] { 1 } else { 2 };
            for &i in &rows[..rcnt] {
                let row_off = DistDataset::upper_row_offset(n, i);
                unsafe {
                    let dst = base.add(row_off);
                    for j in (i + 1)..n {
                        *dst.add(j - i - 1) = eval_pair(i, j);
                    }
                }
            }
        });
    } else {
        for i in 0..(n - 1) {
            let row_off = DistDataset::upper_row_offset(n, i);
            for j in (i + 1)..n {
                upper[row_off + (j - i - 1)] = eval_pair(i, j);
            }
        }
    }

    upper
}
